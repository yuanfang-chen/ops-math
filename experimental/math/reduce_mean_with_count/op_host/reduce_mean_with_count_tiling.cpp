/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file reduce_mean_with_count_tiling.cpp
 * \brief ReduceMeanWithCount算子的tiling实现
 */

#include "tiling/platform/platform_ascendc.h"
#include "log/log.h"
#include "util/math_util.h"
#include "util/platform_util.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "op_host/infershape_reduce_util.h"
#include "../op_kernel/reduce_mean_with_count_tiling_data.h"
#include "../op_kernel/reduce_mean_with_count_tiling_key.h"

#include <algorithm>
#include <array>
#include <bitset>
#include <limits>

namespace optiling {

// ============================================================================
// 常量定义
// ============================================================================

struct ReduceMeanWithCountCompileInfo {};

static constexpr int64_t INPUT_INDEX_X = 0;
static constexpr int64_t INPUT_INDEX_COUNT = 1;
static constexpr int64_t INPUT_INDEX_COUNT_SUM = 2;

static constexpr int64_t ATTR_INDEX_AXES = 0;
static constexpr int64_t ATTR_INDEX_KEEP_DIMS = 1;

static constexpr int64_t OUTPUT_INDEX_Y = 0;

static constexpr size_t MAX_DIM_SIZE_X = 8;

static constexpr int64_t CACHE_LINE_SIZE = 64;

static constexpr int SIZE_OF_HALF = 2;

// 小块大小范围（字节）
static constexpr int SMALL_BLOCK_SIZE_LOWER = 256;
static constexpr int SMALL_BLOCK_SIZE_UPPER = 512;
static constexpr int SMALL_BLOCK_LEN_UPPER = SMALL_BLOCK_SIZE_UPPER/SIZE_OF_HALF;

static constexpr int VECTOR_OP_MASK_LENGTH = 128;
// ============================================================================
// 平台信息获取
// ============================================================================

/**
 * @brief 获取平台信息（UB大小和核心数）
 * @param context Tiling上下文
 * @param ubSize 输出：UB大小
 * @param coreNum 输出：核心数
 * @return 成功返回GRAPH_SUCCESS，失败返回GRAPH_FAILED
 */
static ge::graphStatus GetPlatformInfo(
    gert::TilingContext* context, uint64_t& ubSize, int32_t& coreNum,
    int &blockSize
)
{
    // 获取ubsize coreNum
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    blockSize = Ops::Base::GetUbBlockSize(context);
    return ge::GRAPH_SUCCESS;
}


// ============================================================================
// 输入验证
// ============================================================================

/**
 * @brief 检查输入并获取shape信息
 * @param context Tiling上下文
 * @param inputShapeX 输出：输入X的shape
 * @return 成功返回GRAPH_SUCCESS，失败返回GRAPH_FAILED
 */
static ge::graphStatus GetShapeInfo(
    gert::TilingContext* context,
    gert::Shape& inputShapeX
)
{
    // 获取输入shape信息，如果输入shape 是标量 转换为{1}，否则保持原 shape 不变
    auto inputX = context->GetInputShape(INPUT_INDEX_X);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputX);
    inputShapeX = Ops::Math::OpTiling::EnsureNotScalar(inputX->GetStorageShape());

    auto inputCount = context->GetInputShape(INPUT_INDEX_COUNT);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputCount);
    auto inputShapeCount = Ops::Math::OpTiling::EnsureNotScalar(inputCount->GetStorageShape());

    auto inputCountSum = context->GetInputShape(INPUT_INDEX_COUNT_SUM);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputCountSum);
    auto inputShapeCountSum = Ops::Math::OpTiling::EnsureNotScalar(inputCountSum->GetStorageShape());
    
    auto outY = context->GetOutputShape(OUTPUT_INDEX_Y);
    OP_CHECK_NULL_WITH_CONTEXT(context, outY);

    // shape校验
    OP_CHECK_IF(
        inputShapeCount != inputShapeX ||
        inputShapeCountSum != inputShapeX,
        OP_LOGE(
            context,
            "ReduceMeanWithCount: x,count,count_sum shape should be equal"),
        return ge::GRAPH_FAILED);

    // dataType校验
    const std::set<ge::DataType> supportedDtype = {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16};

    auto inputDescX = context->GetInputDesc(INPUT_INDEX_X);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDescX);
    ge::DataType dataType = inputDescX->GetDataType();
    OP_CHECK_IF(
        supportedDtype.count(dataType) == 0,
        OP_LOGE(context, "ReduceMeanWithCount: invalid dtype"),
        return ge::GRAPH_FAILED);

    auto inputDescCount = context->GetInputDesc(INPUT_INDEX_COUNT);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDescCount);
    OP_CHECK_IF(
        inputDescCount->GetDataType() != dataType,
        OP_LOGE(context, "count dtype not equal to x"),
        return ge::GRAPH_FAILED);

    auto inputDescCountSum = context->GetInputDesc(INPUT_INDEX_COUNT_SUM);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDescCountSum);
    OP_CHECK_IF(
        inputDescCountSum->GetDataType() != dataType,
        OP_LOGE(context, "count_sum dtype not equal to x"),
        return ge::GRAPH_FAILED);
    
    return ge::GRAPH_SUCCESS;
}


// ============================================================================
// 维度处理
// ============================================================================

/**
 * @brief 合并后的维度信息
 */
struct MergedDimInfo {
    size_t dimSize=0;
    std::array<size_t, MAX_DIM_SIZE_X> dim;
    std::array<bool, MAX_DIM_SIZE_X> isR; //<是否为归约轴
    size_t totalLen;
    size_t ylen; //<归约输出大小
};

/**
 * @brief 合并axes并规范化维度
 * @param context Tiling上下文
 * @param axesData axes数据
 * @param axesSize axes数量
 * @param inputShapeX 输入X的shape
 * @param out 输出：合并后的维度信息
 * @return 成功返回GRAPH_SUCCESS，失败返回GRAPH_FAILED
 */
static ge::graphStatus MergeAxes(
    gert::TilingContext* context,
    const int64_t* axesData, size_t axesSize,
    const gert::Shape &inputShapeX,
    MergedDimInfo &out
)
{
    std::array<size_t, MAX_DIM_SIZE_X> rectifiedAxes;
    int64_t inputDimNum = inputShapeX.GetDimNum();

    for(size_t i=0; i<axesSize; i++) {
        int64_t newAxes = axesData[i];
        OP_CHECK_IF(
            newAxes<-inputDimNum || newAxes >= inputDimNum,
            OP_LOGE(
                context,
                "ReduceMeanWithCount: input size too large"),
            return ge::GRAPH_FAILED
        );
        if(newAxes<0) {
            newAxes+=inputShapeX.GetDimNum();
        }
        rectifiedAxes[i] = newAxes;
    }
    
    std::sort(rectifiedAxes.begin(), rectifiedAxes.begin()+axesSize);

    out.dimSize=0;
    out.ylen=1;

    for(size_t i=1; i<axesSize; i++) {
        OP_CHECK_IF(
            rectifiedAxes[i]==rectifiedAxes[i-1],
            OP_LOGE(
                context,
                "ReduceMeanWithCount: duplicate axes"),
            return ge::GRAPH_FAILED);
    }

    // 合并，消除长度为一的维度
    for(size_t i=inputShapeX.GetDimNum(), j=axesSize; i>0; ) {
        // 遍历R轴
        int64_t len=1;
        for(; i>0 && j>0 && i-1 == rectifiedAxes[j-1]; i--, j--) {
            int64_t currentDim=inputShapeX.GetDim(i-1);
            OP_CHECK_IF(
                ge::MulOverflow(len, currentDim, len),
                OP_LOGE(
                    context,
                    "ReduceMeanWithCount: input size too large"),
                return ge::GRAPH_FAILED);
        }
        if(len != 1) {
            out.dim[out.dimSize] = len;
            out.isR[out.dimSize] = true;
            out.dimSize++;
        }

        // 遍历A轴
        len=1;
        for(; i>0 && (j==0 || i-1 != rectifiedAxes[j-1]); i--) {
            int64_t currentDim=inputShapeX.GetDim(i-1);
            OP_CHECK_IF(
                ge::MulOverflow(len, currentDim, len),
                OP_LOGE(
                    context,
                    "ReduceMeanWithCount: input size too large"),
                return ge::GRAPH_FAILED);
        }
        if(len != 1) {
            out.dim[out.dimSize] = len;
            out.isR[out.dimSize] = false;
            out.dimSize++;
        }
    }

    // 再次合并
    size_t newDimSize = 0, totalLen=1;
    for(size_t i=0; i<out.dimSize; ) {
        int k=i++;
        
        size_t len=out.dim[k];
        for(; i<out.dimSize && out.isR[i]==out.isR[k]; i++) {
            OP_CHECK_IF(
                ge::MulOverflow(len, out.dim[i], len),
                OP_LOGE(
                    context,
                    "ReduceMeanWithCount: input size too large"),
                return ge::GRAPH_FAILED);
        }
        out.dim[newDimSize] = len;
        out.isR[newDimSize] = out.isR[k];
        if(!out.isR[k]) out.ylen*=len;
        totalLen*=len;
        newDimSize++;
    }
    out.dimSize = newDimSize;
    out.totalLen = totalLen;

    return ge::GRAPH_SUCCESS;
}

// ============================================================================
// 小块搜索
// ============================================================================

/**
 * @brief 小块信息
 */
struct SmallBlockInfo {
    int64_t s,f,dim_e,sfa,sfr;
    int64_t N_r, N_a;
};

/**
 * @brief 计算向量得分，鼓励利用矢量计算能力
 * @param s 小块大小
 * @param F 前面维度乘积
 * @param e 当前维度大小
 * @param elementSize 元素大小
 * @return 向量得分
 */
static double CalcVectorScore(int64_t s, int64_t F, int64_t e, size_t elementSize, int blockSize)
{
    int64_t e_s = Ops::Base::CeilDiv<int64_t>(e, s);

    double vectorScore = 1.0 / static_cast<double>(
        Ops::Base::CeilAlign<int64_t>(s*F, blockSize/elementSize) *
        e_s
    );

    return vectorScore * e*F;
}

/**
 * @brief 计算缓存得分
 * @param F 小块完整维度乘积
 * @param e 切分维度大小
 * @param elementSize 元素大小
 * @return 缓存得分
 */
static double CalcCacheScore(int64_t F, int64_t e, size_t elementSize)
{
    double cacheScore = 1.0 / static_cast<double>(
        Ops::Base::CeilAlign<int64_t>(e*F, CACHE_LINE_SIZE/elementSize)
    );
    return cacheScore * e*F;
}


/**
 * @brief 搜索最优小块划分
 * 保证最终DTYPE大小在256-512字节之间
 * @note T大小可能不足256字节，可能未对齐sfAligned
 * @param elementSize 元素大小
 * @param dimInfo 合并后的维度信息
 * @return 最优小块信息
 */
static SmallBlockInfo SearchSmallBlockInfo(
    size_t elementSizeD,
    const MergedDimInfo &dimInfo,
    int blockSize
)
{
    SmallBlockInfo out;
    out.s=-1;
    out.dim_e = -1;
    out.f = -1;
    out.sfa = -1;
    out.sfr = -1;
    
    const int kSmallBlockLenUpper = SMALL_BLOCK_SIZE_UPPER / elementSizeD;
    const int kSmallBlockLenLower = SMALL_BLOCK_SIZE_LOWER / elementSizeD;

    int64_t next_F=1, N_r=1, N_a=1, fa=1;
    double maxScore = -1;

    for(size_t i=0; i<dimInfo.dimSize && next_F <= kSmallBlockLenUpper; i++) {
        int64_t now_F = next_F;
        int64_t e = dimInfo.dim[i];
        next_F*=e;

        if (next_F > kSmallBlockLenLower) {
            double cacheScore = CalcCacheScore(now_F, e, elementSizeD);
            // 搜索 s，使得
            // s*now_F >= smallBlockLenLower
            // now_F <= smallBlockLenUpper，所以 now_s >= 1
            int64_t now_s = Ops::Base::CeilDiv<int64_t>(kSmallBlockLenLower, now_F);

            // s*now_F <= smallBlockLenUpper
            const int64_t s_upper = Ops::Base::FloorDiv<int64_t>(kSmallBlockLenUpper, now_F);

            for(; now_s <= s_upper; now_s++) {
                double vectorScore = CalcVectorScore(now_s, now_F, e, elementSizeD, blockSize);
                double totalScore = cacheScore + vectorScore;
                if(totalScore >= maxScore) {
                    // 同样的分数尽量选更大的小块，因为
                    // 1、小块归约成本较大
                    // 2、有利于数据搬运
                    maxScore = totalScore;
                    out.f = now_F;
                    out.dim_e = i;
                    out.s = now_s;
                    if(dimInfo.isR[i]) {
                        out.sfa = fa;
                        out.sfr = now_s * now_F / fa;
                    } else {
                        out.sfa = now_s * fa;
                        out.sfr = now_F / fa;
                    }
                }
            }
        }

        if(!dimInfo.isR[i]) {
            fa *= dimInfo.dim[i];
        }
    }
    if(next_F <= kSmallBlockLenUpper) {
        // s=1，整个输入放进UB
        int64_t now_F = next_F;
        size_t e=1;
        double cacheScore = CalcCacheScore(now_F, e, elementSizeD);
        double vectorScore = CalcVectorScore(1, now_F, e, elementSizeD, blockSize);
            double totalScore = cacheScore + vectorScore;
        if(totalScore >= maxScore) {
            // 同样的分数尽量选更大的小块，因为
            // 1、小块归约成本较大
            // 2、有利于数据搬运
            maxScore = totalScore;
            out.f = now_F;
            out.dim_e = dimInfo.dimSize;
            out.s = 1;
            out.sfa = fa;
            out.sfr = now_F / fa;
        }
    }

    if(static_cast<uint64_t>(out.dim_e) < dimInfo.dimSize) {
        // 存在大块坐标
        if(dimInfo.isR[out.dim_e]) {
            N_r *= Ops::Base::CeilDiv<int64_t>(dimInfo.dim[out.dim_e], out.s);
        } else {
            N_a *= Ops::Base::CeilDiv<int64_t>(dimInfo.dim[out.dim_e], out.s);
        }

        // 非小块的其他维
        for(size_t i=out.dim_e+1; i<dimInfo.dimSize; i++) {
            if(dimInfo.isR[i]) {
                N_r *= dimInfo.dim[i];
            } else {
                N_a *= dimInfo.dim[i];
            }
        }
    }
    out.N_r = N_r;
    out.N_a = N_a;

    return out;
}

// ============================================================================
// 大块搜索
// ============================================================================

struct BigBlockInfo {
    int64_t sn_r, sn_a;
};

static uint64_t CeilLog2(uint64_t x) {
    return x>0 ? 64 - __builtin_clzll(x) : 1;
}

static double LossA(uint64_t K, uint64_t N_r, uint64_t N_a, uint64_t sn_r, uint64_t sn_a) {
    K = std::min(Ops::Base::CeilDiv(N_r, sn_r), K);
    return 1.0 * (sn_r*sn_a + 10*CeilLog2(K)) *
        Ops::Base::CeilDiv(N_r, sn_r*K) *
        Ops::Base::CeilDiv(N_a, sn_a);
}

static double LossB(uint64_t K, uint64_t N_r, uint64_t N_a, uint64_t sn_r, uint64_t sn_a) {
    K = std::min(Ops::Base::CeilDiv(N_a, sn_a), K);
    return static_cast<double>(sn_r*sn_a) *
        Ops::Base::CeilDiv(N_r, sn_r) *
        Ops::Base::CeilDiv(N_a, sn_a*K);
}

/**
 * @brief 计算下一个搜索点
 * @param k 分子
 * @param x 当前值
 * @return 下一个搜索点
 */
static inline int64_t GoNext(int64_t k, int64_t x) {
    return (k / (k/x))+1;
}


// 搜索最优sn_r
static BigBlockInfo SearchBigBlockInfo(
    int64_t C,
    int64_t coreNum,
    const SmallBlockInfo &smallBlockInfo,
    uint32_t &optimalMethod
)
{
    BigBlockInfo res;

    int64_t sn_r = 1, best_sn_r=1;
    int64_t sn_a = 1, best_sn_a=1;
    int64_t N_r=smallBlockInfo.N_r, N_a=smallBlockInfo.N_a;
    uint32_t currentMethod = REDUCE_MEAN_WITH_COUNT_MEHOD_1;
    double lossA, lossB, minLoss = std::numeric_limits<double>::max();

    C = std::min(C, N_r*N_a);

    while(sn_r<=C && sn_r<=N_r) {
        sn_a = 1;
        while(sn_a*sn_r<=C && sn_a <= N_a) {
            if(sn_r * coreNum >= N_r) {
                lossA = LossA(coreNum, N_r, N_a, sn_r, sn_a);
            } else {
                lossA = std::numeric_limits<double>::max();
            }
            if(sn_a * coreNum >= N_a) {
                lossB = LossB(coreNum, N_r, N_a, sn_r, sn_a);
            } else {
                lossB = std::numeric_limits<double>::max();
            }

            if(lossA < lossB) {
                if(lossA < minLoss) {
                    minLoss = lossA;
                    currentMethod = REDUCE_MEAN_WITH_COUNT_MEHOD_0;
                    best_sn_r = sn_r;
                    best_sn_a = sn_a;
                }
            } else {
                // 相同情况用B，因为归约核心利用率低
                if(lossB < minLoss) {
                    minLoss = lossB;
                    currentMethod = REDUCE_MEAN_WITH_COUNT_MEHOD_1;
                    best_sn_r = sn_r;
                    best_sn_a = sn_a;
                }
            }

            int64_t next_sn_a = sn_a + 1;
            if(sn_a < N_a) {
                next_sn_a = GoNext(N_a, sn_a);
            }
            if(sn_a < C) {
                next_sn_a = std::min(next_sn_a, GoNext(C, sn_a));
            }
            sn_a = next_sn_a;

        }

        int64_t next_sn_r = sn_r + 1;
        if(sn_r < N_r) {
            next_sn_r = GoNext(N_r, sn_r);
        }
        if(sn_r < C) {
            next_sn_r = std::min(next_sn_r, GoNext(C, sn_r));
        }
        sn_r = next_sn_r;
    }
    
    optimalMethod = currentMethod;

    res.sn_r = best_sn_r;
    res.sn_a = best_sn_a;
    return res;
}


// ============================================================================
// 填充tilingdata
// ============================================================================

/**
 * @brief 左移复制bitset
 * @param bitset 位集合
 * @param stride 步长
 * @param copy_count 复制次数
 */
static void DuplicateBitset(
    std::bitset<SMALL_BLOCK_LEN_UPPER> &bitset,
    size_t stride,
    size_t copy_count
)
{
    size_t half_copy_count = copy_count >> 1;

    size_t j=1;
    for(j=1; j<=half_copy_count; j<<=1) {
        bitset |= bitset << (j*stride);
    }

    // 如bin(27)=0b11011，
    // 0b0000000000000001 -- 0         j
    // 0b0000000000000011 -- b |= b << 1*stride
    // 0b0000000000001111 -- b |= b << 2*stride
    // 0b0000000011111111 -- b |= b << 4*stride
    // 0b1111111111111111 -- b |= b << 8*stride
    // 现在已重复了16次             j=16
    // 接下来再复制11次
    // 16+11 = 27

    size_t rem = copy_count - j;
    if(rem>0) {
        bitset |= bitset << (rem*stride);
    }
}

static void BitsetToMask(
    const std::bitset<SMALL_BLOCK_LEN_UPPER> &low64,
    const std::bitset<SMALL_BLOCK_LEN_UPPER> &bitset,
    uint64_t mask[4],
    int maxLen
)
{    std::bitset<SMALL_BLOCK_LEN_UPPER> bitset2{bitset};
    for(size_t i=0; i<4; i++) {
        uint64_t mask2 = maxLen<64 ? (maxLen>0 ? (1ULL << maxLen)-1 : 0ULL) : -1ULL;
        mask[i] = (bitset2&low64).to_ullong() & mask2;
        bitset2 >>= std::numeric_limits<uint64_t>::digits;
        maxLen-=64;
    }
}

static void FillMask(
    int64_t dim_e,
    int64_t s,
    const MergedDimInfo &dimInfo,
    uint64_t maskA[4],
    uint64_t maskR[4],
    const int maxLen
)
{
    const std::bitset<SMALL_BLOCK_LEN_UPPER> low64{std::numeric_limits<uint64_t>::max()};
    std::bitset<SMALL_BLOCK_LEN_UPPER> r_coord_bitset;
    std::bitset<SMALL_BLOCK_LEN_UPPER> a_coord_bitset;
    
    r_coord_bitset.set(0);
    a_coord_bitset.set(0);
    for(size_t i=0, stride=1; i<=static_cast<size_t>(dim_e) && i<dimInfo.dimSize; i++) {
        size_t current_len = 
            i==static_cast<size_t>(dim_e) ? s : dimInfo.dim[i];
        if(dimInfo.isR[i]) {
            // R轴
            DuplicateBitset(r_coord_bitset, stride, current_len);
        } else {
            // A轴
            DuplicateBitset(a_coord_bitset, stride, current_len);
        }
        stride *= dimInfo.dim[i];
    }

    BitsetToMask(low64, a_coord_bitset, maskA, maxLen);
    BitsetToMask(low64, r_coord_bitset, maskR, maxLen);

}

// 填充maskClear
// sfa：完整小块大小
static void FillClearMask(
    int64_t sfa_AlignedToBlockSizeT,
    int64_t sfa,
    uint64_t maskClear[2][2]
)
{
    uint64_t *maskFlat = &maskClear[0][0];
    for (int i = 0; i < 4; i++) {
        // 如果结束边界在当前字之前，掩码为 0
        if (sfa_AlignedToBlockSizeT <= i * 64) {
            maskFlat[i] = 0;
            continue;
        }
        uint64_t A = (sfa_AlignedToBlockSizeT < (i+1)*64) ?
                     (sfa_AlignedToBlockSizeT < i*64 ? 0 : (1ull << (sfa_AlignedToBlockSizeT - i*64))) : 0;
        uint64_t B = (sfa < (i+1)*64) ?
                     (sfa < i*64 ? 1 : (1ull << (sfa - i*64))) : 0;
        maskFlat[i] = A - B;
    }
}

static void FillTilingInfo(
    int elementSizeD,
    int elementSizeT,
    int blockSize,
    const SmallBlockInfo &smallBlockInfo,
    const BigBlockInfo &bigBlockInfo,
    const MergedDimInfo &dimInfo,
    ReduceMeanWithCountTilingData *out
)
{
    constexpr int kComplete = 0;
    constexpr int kIncomplete = 1;

    out->R_QAxis.dimCount=0;
    out->A_QAxis.dimCount=0;

    int64_t dim_e = smallBlockInfo.dim_e, s = smallBlockInfo.s;

    size_t stride = 1, out_stride = 1, fa=1;
    if(static_cast<uint64_t>(dim_e) < dimInfo.dimSize) {
        // 存在大块坐标
        for(size_t i=0; i < static_cast<uint64_t>(dim_e); i++) {
            stride *= dimInfo.dim[i];
            if(!dimInfo.isR[i]) {
                out_stride *= dimInfo.dim[i];
            }
        }
        fa = out_stride;

        // 从dim_e开始计算
        QAxis *coordInfo;

        if(dimInfo.isR[dim_e]) {
            coordInfo = &out->R_QAxis;
        } else {
            coordInfo = &out->A_QAxis;

            out->A_QAxis.out_stride[coordInfo->dimCount] = out_stride*s;
            out_stride *= dimInfo.dim[dim_e];
        }
        // 因为不会加 dim[es] 中 i_{dim[es]} = ceil(e/s)（最后一块）的长度
        // 所以不需要特殊处理
        coordInfo->stride[coordInfo->dimCount] = stride * s;
        
        coordInfo->len[coordInfo->dimCount] = Ops::Base::CeilDiv(dimInfo.dim[dim_e], static_cast<size_t>(s));

        if(dimInfo.dim[dim_e] % s != 0) {
            // 不完整块
            out->isAIncomplete = !dimInfo.isR[dim_e];
            out->isRIncomplete = dimInfo.isR[dim_e];
        } else {
            out->isAIncomplete = false;
            out->isRIncomplete = false;
        }
        stride *= dimInfo.dim[dim_e];
        coordInfo->dimCount++;


        // 其他维
        for(size_t i=dim_e+1; i<dimInfo.dimSize; i++) {
            if(dimInfo.isR[i]) {
                coordInfo = &out->R_QAxis;
            } else {
                coordInfo = &out->A_QAxis;
                out->A_QAxis.out_stride[coordInfo->dimCount] = out_stride;
                out_stride *= dimInfo.dim[i];
            }
            
            coordInfo->stride[coordInfo->dimCount] = stride;
            coordInfo->len[coordInfo->dimCount] = dimInfo.dim[i];
            coordInfo->dimCount++;

            stride *= dimInfo.dim[i];
        }

        const int completeLen = s;
        const int incompleteLen = dimInfo.dim[dim_e] % smallBlockInfo.s;
        out->sf[kComplete] = completeLen * smallBlockInfo.f;
        out->sf[kIncomplete] = incompleteLen * smallBlockInfo.f;
        out->sf_AlignedToBlockSize = Ops::Base::CeilAlign(out->sf[kComplete],
            blockSize / elementSizeD);
        out->sf_AlignedToBlockSizeT = Ops::Base::CeilAlign(out->sf[kComplete],
            blockSize / elementSizeT);
        if(dimInfo.isR[dim_e]) {
            out->sfa[kComplete] = fa;
            out->sfa[kIncomplete] = fa;
        } else {
            out->sfa[kComplete] = completeLen * fa;
            out->sfa[kIncomplete] = incompleteLen * fa;
        }
        out->sfr = smallBlockInfo.sfr;
        out->sfa_AlignedToBlockSize = Ops::Base::CeilAlign(out->sfa[kComplete],
            blockSize / elementSizeD);
        out->sfa_AlignedToBlockSizeT = Ops::Base::CeilAlign(out->sfa[kComplete],
            blockSize / elementSizeT);
        out->sfr_AlignedToBlockSize = Ops::Base::CeilAlign(smallBlockInfo.sfr,
            static_cast<int64_t>(blockSize / elementSizeD));
        out->f = smallBlockInfo.f;
        out->e = dimInfo.dim[smallBlockInfo.dim_e];
        out->s = smallBlockInfo.s;
        out->es = out->e / out->s;

        out->N_r = smallBlockInfo.N_r;
        out->N_a = smallBlockInfo.N_a;
        out->sn_r = bigBlockInfo.sn_r;
        out->sn_a = bigBlockInfo.sn_a;


    } else { //static_cast<uint64_t>(dim_e) >= dimInfo.dimSize
        // 单块归约

        out->sf[kComplete] = dimInfo.totalLen;
        out->sf[kIncomplete] = dimInfo.totalLen;
        out->sf_AlignedToBlockSize = Ops::Base::CeilAlign(dimInfo.totalLen, static_cast<size_t>(blockSize / elementSizeD));
        out->sf_AlignedToBlockSizeT = Ops::Base::CeilAlign(dimInfo.totalLen,
            static_cast<size_t>(blockSize / elementSizeT)
        );
        out->sfa[kComplete] = dimInfo.ylen;
        out->sfa[kIncomplete] = dimInfo.ylen;
        out->sfa_AlignedToBlockSize = Ops::Base::CeilAlign(dimInfo.ylen, 
            static_cast<size_t>(blockSize / elementSizeD));
        out->sfa_AlignedToBlockSizeT = Ops::Base::CeilAlign(dimInfo.ylen,
            static_cast<size_t>(blockSize / elementSizeT));
        out->sfr = smallBlockInfo.sfr;
        out->sfr_AlignedToBlockSize = Ops::Base::CeilAlign(static_cast<size_t>(smallBlockInfo.sfr), static_cast<size_t>(blockSize / elementSizeD));
        out->f = dimInfo.totalLen;
        out->e = 1;
        out->s = 1;
        out->es = 1;

        out->N_r = 1;
        out->N_a = 1;
        out->sn_r = 1;
        out->sn_a = 1;

    }

    FillMask(smallBlockInfo.dim_e, smallBlockInfo.s, dimInfo, out->maskA, out->maskR, out->sf[0]);
    FillClearMask(out->sfa_AlignedToBlockSizeT, out->sfa[kComplete], out->maskClear);
    out->ylen = dimInfo.ylen;
}


// ============================================================================
// 空间分配
// ============================================================================


/**
 * @brief 计算容量C=sna*snr
 * @param ubSize UB大小
 * @param blockSize BLOCK_SIZE
 * @param elementSizeD 输入元素类型大小
 * @param isBfloat16 输入是否为bfloat16
 * @param elementSizeD 计算元素类型大小
 * @param sfa sfa值
 * @return 容量C
 */
static inline int64_t CalcC(
    uint64_t ubSize, int blockSize, uint64_t elementSizeT, uint64_t elementSizeD,
    bool isBfloat16, uint64_t sf, uint64_t sfa, uint64_t sfr
)
{
    const auto sf_aligned = Ops::Base::CeilAlign(sf, blockSize / elementSizeD);
    const auto sfa_aligned = Ops::Base::CeilAlign(sfa, blockSize / elementSizeD);
    const auto sfr_aligned = Ops::Base::CeilAlign(sfr, blockSize / elementSizeD);
    const auto sf_alignedT = Ops::Base::CeilAlign(sf, blockSize / elementSizeT);
    const auto sfa_alignedT = Ops::Base::CeilAlign(sfa, blockSize / elementSizeT);
    
    uint64_t denominator = 0;

    // 输入输出
    denominator += 3 * elementSizeT * sf_alignedT;
    denominator += elementSizeT * sfa_alignedT;

    // 类型转换
    if(isBfloat16) {
        denominator += 3 * sizeof(float) * sf_aligned;
    } else {
        denominator += 3 * elementSizeD * sf_aligned;
    }

    // calcTmp4~calcTmp5
    denominator += 2 * elementSizeD * sf_aligned;
    // calcTmp6
    denominator += 2 * elementSizeD * sfa_aligned;
    // calcTmp7: union(ReduceTempTensor2, gatheredTempTensor)
    ubSize -=  elementSizeD * std::max(2*sfa_aligned, sfr_aligned);
    // calcTmp8,9,10
    denominator += 3 * elementSizeD * sfa_aligned;
    // CalcTmp11: gatherMask
    ubSize -=  sizeof(uint64_t) * 4;

    return Ops::Base::FloorDiv(ubSize, denominator);
}

/**
 * @brief 分配工作空间
 * @param context Tiling上下文
 * @param coreNum 核心数
 * @param elementSizeD 计算元素大小
 * @param smallBlockInfo 小块信息
 * @param data tiling信息
 * @return 成功返回GRAPH_SUCCESS，失败返回GRAPH_FAILED
 */
static ge::graphStatus AllocateWorkSpaceForMethodA(
    gert::TilingContext* context,
    int32_t coreNum, int elementSizeD,
    const SmallBlockInfo &smallBlockInfo,
    const ReduceMeanWithCountTilingData *data,
    int blockSize
)
{
    if(coreNum<=1) {
        // 单核不涉及核间同步
        return ge::GRAPH_SUCCESS;
    }

    // 归约临时内存 sn_A×sn_R×sfa_Aligned × floor(coreNum/2)
    size_t sna = data->sn_a;
    size_t snr = data->sn_r;

    size_t sfa_alignedD = Ops::Base::CeilAlign<size_t>(smallBlockInfo.sfa, blockSize/elementSizeD);
    size_t tmp = sna * snr * sfa_alignedD * Ops::Base::CeilDiv(coreNum, 2) * elementSizeD;
    
    // 如需要使用系统workspace需要调用GetLibApiWorkSpaceSize获取系统workspace的大小。
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();

    // 通过框架获取workspace的指针，GetWorkspaceSizes入参为所需workspace的块数。当前限制使用一块。
    size_t *currentWorkspace = context->GetWorkspaceSizes(1); 
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);

    // 设置总的workspace的数值大小，总的workspace空间由框架来申请并管理。
    currentWorkspace[0] = tmp + sysWorkspaceSize;

    return ge::GRAPH_SUCCESS;
}

// ============================================================================
// Tiling 主函数
// ============================================================================

/**
 * @brief 获取类型转换结果
 * @param type 输入类型
 * @param out 输出计算类型
 * @return 成功返回GRAPH_SUCCESS，失败返回GRAPH_FAILED
 */
static ge::graphStatus GetCast(ge::DataType type, ge::DataType &out) {
    switch(type) {
        case ge::DT_FLOAT:
            out=ge::DT_FLOAT;
            break;
        case ge::DT_FLOAT16:
#if defined(HIGH_PERFORMANCE) && HIGH_PERFORMANCE == 1
            out=ge::DT_FLOAT; 
#else
            out=ge::DT_FLOAT;
#endif
            break;
        case ge::DT_BF16:
            out=ge::DT_FLOAT;
            break;
        default:
            return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

/**
 * @brief ReduceMeanWithCount算子的tiling分发入口
 * @param context Tiling上下文
 * @return 成功返回GRAPH_SUCCESS，失败返回GRAPH_FAILED
 */
static ge::graphStatus ReduceMeanWithCountTilingFunc(gert::TilingContext* context)
{
    // 获取平台运行信息
    uint64_t ubSize;
    int32_t coreNum;
    int blockSize;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNum, blockSize) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"),
        return ge::GRAPH_FAILED
    );

    // 检查输入，获取shape
    gert::Shape inputShapeX;
    OP_CHECK_IF(
        GetShapeInfo(context, inputShapeX) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetShapeInfo error"),
        return ge::GRAPH_FAILED
    );

    // 处理axes
    auto attrs = context->GetAttrs();
    auto axes = attrs->GetListInt(ATTR_INDEX_AXES);
    MergedDimInfo mergedDimInfo;
    OP_CHECK_IF(
        MergeAxes(context, axes->GetData(), axes->GetSize(), inputShapeX, mergedDimInfo) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "MergeAxes error"),
        return ge::GRAPH_FAILED
    );

    // 搜索小分块
    ge::DataType dataTypeT = context->GetInputTensor(INPUT_INDEX_X)->GetDataType();
    ge::DataType dataTypeD;
    OP_CHECK_IF(
        GetCast(dataTypeT, dataTypeD) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "Unsupported input data type"),
        return ge::GRAPH_FAILED
    );

    const size_t elementSizeT = GetSizeByDataType(dataTypeT);
    const size_t elementSizeD = GetSizeByDataType(dataTypeD);
    SmallBlockInfo smallBlockInfo = SearchSmallBlockInfo(elementSizeD, mergedDimInfo, blockSize);

    const int64_t C = CalcC(
        ubSize, blockSize, elementSizeT, elementSizeD, dataTypeT==ge::DataType::DT_BF16,
        smallBlockInfo.s*smallBlockInfo.f, smallBlockInfo.sfa, smallBlockInfo.sfr
    );

    // 搜索大分块
    uint32_t optimalMethod=-1;
    BigBlockInfo bigBlockInfo = SearchBigBlockInfo(
        C, coreNum, smallBlockInfo, optimalMethod
    );

    // 输出 tiling data
    ReduceMeanWithCountTilingData* tiling = context->GetTilingData<ReduceMeanWithCountTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(
        memset_s(tiling, sizeof(ReduceMeanWithCountTilingData), 0, sizeof(ReduceMeanWithCountTilingData)) != EOK,
        OP_LOGE(context, "Set tiling data error"), return ge::GRAPH_FAILED
    );

    FillTilingInfo(elementSizeD, elementSizeT, blockSize, smallBlockInfo, bigBlockInfo, mergedDimInfo, tiling);

    // 分配GlobalMemory
    if(optimalMethod == REDUCE_MEAN_WITH_COUNT_MEHOD_0) {
        OP_CHECK_IF(
            AllocateWorkSpaceForMethodA(
                context, coreNum, elementSizeD, smallBlockInfo, tiling, blockSize
            ) != ge::GRAPH_SUCCESS,
            OP_LOGE(context, "AllocateWorkSpace error"),
            return ge::GRAPH_FAILED
        );
        
        int64_t work = Ops::Base::CeilDiv(smallBlockInfo.N_r, bigBlockInfo.sn_r);
        coreNum = std::min(
            work,
            static_cast<int64_t>(coreNum)
        );
        tiling->smallTileLen = Ops::Base::FloorDiv(work, static_cast<int64_t>(coreNum));
        tiling->bigCores = work % coreNum;
    } else {
        int64_t work = Ops::Base::CeilDiv(smallBlockInfo.N_a, bigBlockInfo.sn_a);
        coreNum = std::min(
            work,
            static_cast<int64_t>(coreNum)
        );
        tiling->smallTileLen = Ops::Base::FloorDiv(work, static_cast<int64_t>(coreNum));
        tiling->bigCores = work % coreNum;
    }

    context->SetBlockDim(coreNum);
    tiling->method = optimalMethod;
    
    const int32_t kVectorOpDataBlockLen = VECTOR_OP_MASK_LENGTH / elementSizeD * 2;

    // tilingKey
    uint32_t D_T_X = static_cast<int>(dataTypeT);
    uint32_t smallBlockWidth, smallReduceMethod=-1;
    if(tiling->sf_AlignedToBlockSize <= kVectorOpDataBlockLen) {
        smallBlockWidth = SMALL_BLOCK_WIDTH_1;
    } else {
        smallBlockWidth = SMALL_BLOCK_WIDTH_2;
    }
    if(tiling->sfa[0]==1) {
        smallReduceMethod = SMALL_REDUCE_METHOD_FULL_REDUCE;
    } else if(tiling->sfr==1) {
        smallReduceMethod = SMALL_REDUCE_METHOD_NO_REDUCE;
    } else {
        smallReduceMethod = SMALL_REDUCE_METHOD_GATHER;
    }
    ASCENDC_TPL_SEL_PARAM(context, D_T_X, optimalMethod, smallBlockWidth, smallReduceMethod);


    OP_LOGD(context, "TileFinished");
// 输出大分块、小分块、tilingData信息用于调试
    std::cerr << "=== Tiling Debug Info ===" << std::endl;
    std::cerr << "SmallBlockInfo: s=" << smallBlockInfo.s 
              << ", f=" << smallBlockInfo.f 
              << ", dim_e=" << smallBlockInfo.dim_e 
              << ", N_r=" << smallBlockInfo.N_r 
              << ", N_a=" << smallBlockInfo.N_a << std::endl;
    
    std::cerr << "BigBlockInfo: sn_r=" << bigBlockInfo.sn_r 
              << ", sn_a=" << bigBlockInfo.sn_a << std::endl;
    std::cerr << "MergedDimInfo:" << std::endl;
    std::cerr << "  dimSize: " << mergedDimInfo.dimSize << std::endl;
    std::cerr << "  totalLen: " << mergedDimInfo.totalLen << std::endl;
    std::cerr << "  ylen: " << mergedDimInfo.ylen << std::endl;
    
    std::cerr << "  dim: [";
    for (size_t i = 0; i < mergedDimInfo.dimSize && i < MAX_DIM_SIZE_X; ++i) {
        std::cerr << mergedDimInfo.dim[i];
        if (i < mergedDimInfo.dimSize - 1) std::cerr << ", ";
    }
    std::cerr << "]" << std::endl;
    
    std::cerr << "  isR: [";
    for (size_t i = 0; i < mergedDimInfo.dimSize && i < MAX_DIM_SIZE_X; ++i) {
        std::cerr << (mergedDimInfo.isR[i] ? "R" : "A");
        if (i < mergedDimInfo.dimSize - 1) std::cerr << ", ";
    }
    std::cerr << "]" << std::endl;
        std::cerr << "========== ReduceMeanWithCountTilingData ==========" << std::endl;
    
    // ARsFAxis
    std::cerr << "--- ARsFAxis ---" << std::endl;
    std::cerr << "  A_QAxis.dimCount: " << (int)tiling->A_QAxis.dimCount << std::endl;
    std::cerr << "  A_QAxis.stride: ";
    for (int i = 0; i < tiling->A_QAxis.dimCount && i < HALF_MAX_DIM_SIZE; ++i) {
        std::cerr << tiling->A_QAxis.stride[i] << " ";
    }
    std::cerr << std::endl;
    std::cerr << "  A_QAxis.len: ";
    for (int i = 0; i < tiling->A_QAxis.dimCount && i < HALF_MAX_DIM_SIZE; ++i) {
        std::cerr << tiling->A_QAxis.len[i] << " ";
    }
    std::cerr << std::endl;
    std::cerr << "  A_QAxis.out_stride: ";
    for (int i = 0; i < tiling->A_QAxis.dimCount && i < HALF_MAX_DIM_SIZE; ++i) {
        std::cerr << tiling->A_QAxis.out_stride[i] << " ";
    }
    std::cerr << std::endl;
    
    std::cerr << "  R_QAxis.dimCount: " << (int)tiling->R_QAxis.dimCount << std::endl;
    std::cerr << "  R_QAxis.stride: ";
    for (int i = 0; i < tiling->R_QAxis.dimCount && i < HALF_MAX_DIM_SIZE; ++i) {
        std::cerr << tiling->R_QAxis.stride[i] << " ";
    }
    std::cerr << std::endl;
    std::cerr << "  R_QAxis.len: ";
    for (int i = 0; i < tiling->R_QAxis.dimCount && i < HALF_MAX_DIM_SIZE; ++i) {
        std::cerr << tiling->R_QAxis.len[i] << " ";
    }
    std::cerr << std::endl;
    
    std::cerr << "  sf[2]: [" << tiling->sf[0] << ", " << tiling->sf[1] << "]" << std::endl;
    std::cerr << "  sf_AlignedToBlockSize: " << tiling->sf_AlignedToBlockSize << std::endl;
    std::cerr << "  sf_AlignedToBlockSizeT: " << tiling->sf_AlignedToBlockSizeT << std::endl;
    std::cerr << "  sfa[2]: [" << tiling->sfa[0] << ", " << tiling->sfa[1] << "]" << std::endl;
    std::cerr << "  sfa_AlignedToBlockSize: " << tiling->sfa_AlignedToBlockSize << std::endl;
    std::cerr << "  sfa_AlignedToBlockSizeT: " << tiling->sfa_AlignedToBlockSizeT << std::endl;
    std::cerr << "  sfr_AlignedToBlockSize: " << tiling->sfr_AlignedToBlockSize << std::endl;
    std::cerr << "  f: " << tiling->f << std::endl;
    std::cerr << "  e: " << tiling->e << std::endl;
    std::cerr << "  s: " << tiling->s << std::endl;
    std::cerr << "  es: " << tiling->es << std::endl;
    // mask 跳过打印
    std::cerr << "  isAIncomplete: " << tiling->isAIncomplete << std::endl;
    std::cerr << "  isRIncomplete: " << tiling->isRIncomplete << std::endl;
    
    // 其他成员
    std::cerr << "--- Other members ---" << std::endl;
    std::cerr << "  N_r: " << tiling->N_r << std::endl;
    std::cerr << "  N_a: " << tiling->N_a << std::endl;
    std::cerr << "  sn_r: " << tiling->sn_r << std::endl;
    std::cerr << "  sn_a: " << tiling->sn_a << std::endl;
    std::cerr << "  ylen: " << tiling->ylen << std::endl;
    std::cerr << "  smallTileLen: " << tiling->smallTileLen << std::endl;
    std::cerr << "  bigCores: " << tiling->bigCores << std::endl;
    std::cerr << "method == " << optimalMethod << std::endl;
    std::cerr << "coreNum == " << coreNum << std::endl;
    printf("  maskA = %08lx%08lx%08lx%08lx\n", tiling->maskA[3], tiling->maskA[2], tiling->maskA[1], tiling->maskA[0]);
    printf("  maskR = %08lx%08lx%08lx%08lx\n", tiling->maskR[3], tiling->maskR[2], tiling->maskR[1], tiling->maskR[0]);
    std::cerr << "====================================================" << std::endl;


    return ge::GRAPH_SUCCESS;
}


// ============================================================================
// Tiling 注册
// ============================================================================

/**
 * @brief Tiling解析函数
 * @param context Tiling解析上下文
 * @return 成功返回GRAPH_SUCCESS
 */
static ge::graphStatus TilingParseForReduceMeanWithCount([[maybe_unused]] gert::TilingParseContext* context)
{   
    // AscendC 算子可以直接返回SUCCESS提升性能，硬件信息可在运行时获取
    return ge::GRAPH_SUCCESS;
}

// tiling注册入口
IMPL_OP_OPTILING(ReduceMeanWithCount).Tiling(ReduceMeanWithCountTilingFunc).TilingParse<ReduceMeanWithCountCompileInfo>(TilingParseForReduceMeanWithCount);
} // namespace optiling
