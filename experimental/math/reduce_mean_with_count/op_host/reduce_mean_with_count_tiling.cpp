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

static constexpr size_t MAX_DIM_SIZE_X = 64;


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
static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int32_t& coreNum)
{
    // 获取ubsize coreNum
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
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
    // auto outShapeY = Ops::Math::OpTiling::EnsureNotScalar(outY->GetStorageShape());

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
    std::array<bool, MAX_DIM_SIZE_X> isR;
    size_t totalLen;
    size_t ylen;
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
    int64_t s,f,dim_e,sfa;
    int64_t N_r, N_a;
};

/**
 * @brief 计算向量得分
 * @param s 小块大小
 * @param F 前面维度乘积
 * @param e 当前维度大小
 * @param elementSize 元素大小
 * @return 向量得分
 */
template <bool isTune = false>
static double CalcVectorScore(int64_t s, int64_t F, int64_t e, size_t elementSize)
{
    // vector_score = (e * F) / ( ceil(s * F / W) * ceil(e / s) * W )
    // cache_score = (e * F) / ( ceil(e * F / C) * C )
    int64_t e_s = Ops::Base::CeilDiv<int64_t>(e, s);

    double vectorScore = 1.0 / static_cast<double>(
        Ops::Base::CeilAlign<int64_t>(s*F, VECTOR_SIZE_W/elementSize) *
        e_s
    );

    if constexpr (isTune) {
        printf(
            "ReduceMeanWithCount",
            "vectorScore = %f",
            vectorScore
        );
    }

    return vectorScore * e*F;
}

/**
 * @brief 计算缓存得分
 * @param F 前面维度乘积
 * @param e 当前维度大小
 * @param elementSize 元素大小
 * @return 缓存得分
 */
template <bool isTune = false>
static double CalcCacheScore(int64_t F, int64_t e, size_t elementSize)
{
    double cacheScore = 1.0 / static_cast<double>(
        Ops::Base::CeilAlign<int64_t>(e*F, CACHE_LINE_SIZE/elementSize)
    );

    if constexpr (isTune) {
        printf(
            "ReduceMeanWithCount",
            "cacheScore = %f",
            cacheScore
        );
    }

    return cacheScore * e*F;
}


/**
 * @brief 搜索最优小块划分
 * @param elementSize 元素大小
 * @param dimInfo 合并后的维度信息
 * @return 最优小块信息
 */
static SmallBlockInfo SearchSmallBlockInfo(
    size_t elementSizeT, size_t elementSizeD,
    const MergedDimInfo &dimInfo
)
{
    SmallBlockInfo out;
    out.s=-1;
    out.dim_e = -1;
    out.f = -1;
    out.sfa = -1;
    

    const int kSmallBlockLenUpper = SMALL_BLOCK_SIZE_UPPER / elementSizeD;
    const int kSmallBlockLenLower = SMALL_BLOCK_SIZE_LOWER / elementSizeD;

    int64_t next_F=1, N_r=1, N_a=1, fa=1;
    double maxScore = -1;

    for(size_t i=0; i<dimInfo.dimSize && next_F <= kSmallBlockLenUpper; i++) {
        int64_t now_F = next_F;
        int64_t e = dimInfo.dim[i];
        next_F*=e;
        if (next_F <= kSmallBlockLenLower) {
            continue;
        }

        // now_F*e > kSmallBlockLenLower
        
        double cacheScore = CalcCacheScore(now_F, e, elementSizeT);
        // 搜索 s，使得
        // s*now_F >= smallBlockLenLower
        // now_F <= smallBlockLenUpper，所以 now_s >= 1
        int64_t now_s = Ops::Base::CeilDiv<int64_t>(kSmallBlockLenLower, now_F);

        // s*now_F <= smallBlockLenUpper
        const int64_t s_upper = Ops::Base::FloorDiv<int64_t>(kSmallBlockLenUpper, now_F);

        for(; now_s <= s_upper; now_s++) {
            double vectorScore = CalcVectorScore(now_s, now_F, e, elementSizeD);
            double totalScore = cacheScore + vectorScore;
            if(totalScore >= maxScore) {
                // 同样的分数尽量选更大的小块，因为小块归约成本较大
                maxScore = totalScore;
                out.f = now_F;
                out.dim_e = i;
                out.s = now_s;
                out.sfa = now_s * fa;
            }
        }
        if(!dimInfo.isR[i]) {
            fa *= dimInfo.dim[i];
        }
    }
    if(next_F <= kSmallBlockLenUpper) {
        // s=1
        int64_t now_F = next_F;
        size_t e=1;
        double cacheScore = CalcCacheScore(now_F, e, elementSizeT);
        double vectorScore = CalcVectorScore(1, now_F, e, elementSizeD);
            double totalScore = cacheScore + vectorScore;
        if(totalScore >= maxScore) {
            // 同样的分数尽量选更大的小块，因为小块归约成本较大
            maxScore = totalScore;
            out.f = now_F;
            out.dim_e = dimInfo.dimSize;
            out.s = 1;
            out.sfa = fa;
        }
    }

    if(static_cast<uint64_t>(out.dim_e) < dimInfo.dimSize) {
        // 存在大块坐标

        if(dimInfo.isR[out.dim_e]) {
            N_r *= Ops::Base::CeilDiv<int64_t>(dimInfo.dim[out.dim_e], out.s);
        } else {
            N_a *= Ops::Base::CeilDiv<int64_t>(dimInfo.dim[out.dim_e], out.s);
        }

        // 其他维
        for(size_t i=out.dim_e+1; i<dimInfo.dimSize; i++) {
            if(dimInfo.isR[out.dim_e]) {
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
    size_t n_r, n_a;
};

/**
 * @brief 计算方法A的损失（并行算R，二叉树归约）
 * @param K 核心数
 * @param N_r R轴数量
 * @param N_a A轴数量
 * @param C 容量
 * @param n_r 每轮R数量
 * @return 损失值
 */
static double LossA(uint64_t K, uint64_t N_r, uint64_t N_a, uint64_t C, uint64_t n_r) {
    uint64_t n_a = Ops::Base::FloorDiv(C, n_r);
    return (Ops::Base::CeilDiv(n_r, K) + log2(K)) *
        Ops::Base::CeilDiv(N_r, n_r) *
        Ops::Base::CeilDiv(N_a, n_a) *
        n_a;
}

/**
 * @brief 计算方法B的损失（顺序算R）
 * @param K 核心数
 * @param N_r R轴数量
 * @param N_a A轴数量
 * @param C 容量
 * @param n_r 每轮R数量
 * @return 损失值
 */
// static double LossB(uint64_t K, uint64_t N_r, uint64_t N_a, uint64_t C, uint64_t n_r) {
//     uint64_t n_a = Ops::Base::FloorDiv(C, n_r);
//     return static_cast<double>(n_r) *
//         Ops::Base::CeilDiv(N_r, n_r)  *
//         Ops::Base::CeilDiv(N_a, n_a) *
//         Ops::Base::CeilDiv(n_a, K);
// }

/**
 * @brief 计算下一个搜索点
 * @param k 当前值
 * @param x 目标值
 * @return 下一个搜索点
 */
static inline int64_t GoNext(int64_t k, int64_t x) {
    return (k / (k/x))+1;
}

/**
 * @brief 计算容量C
 * @param ubSize UB大小
 * @param elementSize1 元素大小1
 * @param elementSize2 元素大小2
 * @param sfa sfa值
 * @return 容量
 */
static inline int64_t CalcC(uint64_t ubSize, uint64_t elementSize1, uint64_t elementSize2, uint64_t sfa) {
    return Ops::Base::FloorDiv((ubSize - 2*sfa)/4*3, (12*elementSize1 + 7*elementSize2)*sfa);
}

/**
 * 搜索最优n_r和计算方法
 */
static BigBlockInfo SearchBigBlockInfo(
    uint64_t ubSize, uint64_t elementSize1, uint64_t elementSize2,
    int64_t coreNum,
    const SmallBlockInfo &smallBlockInfo,
    int &optimumMethod
)
{
    BigBlockInfo res;

    int64_t n_r = 1, best_n_r=1;
    int64_t N_r=smallBlockInfo.N_r, N_a=smallBlockInfo.N_a, sfa=smallBlockInfo.sfa;
    int currentMethod = REDUCE_MEAN_WITH_COUNT_MEHOD_A;
    double lossA, minLoss = std::numeric_limits<double>::max();

    int64_t C = std::min(CalcC(ubSize, elementSize1, elementSize2, sfa), N_r*N_a);

    std::cout << "### ubSize=" << ubSize << std::endl;
    std::cout << "### C1=" << CalcC(ubSize, elementSize1, elementSize2, sfa) << std::endl;
    std::cout << "### C=" << C << std::endl;

    while(n_r<=C && n_r<=N_r) {
        lossA = LossA(coreNum, N_r, N_a, C, n_r);
        // lossB = LossB(coreNum, N_r, N_a, C, n_r);

        // if(lossA < lossB) {
            if(lossA < minLoss) {
                minLoss = lossA;
                currentMethod = REDUCE_MEAN_WITH_COUNT_MEHOD_A;
                best_n_r = n_r;
            }
        // } else {
        //     // 相同情况用B，因为归约核心利用率低
        //     if(lossB < minLoss) {
        //         minLoss = lossB;
        //         currentMethod = REDUCE_MEAN_WITH_COUNT_MEHOD_B;
        //         best_n_r = n_r;
        //     }
        // }

        int64_t next_n_r = n_r + 1;
        if(n_r < N_r) {
            next_n_r = GoNext(N_r, n_r);
        }
        if(n_r < C) {
            next_n_r = std::min(next_n_r, GoNext(C, n_r));
        }
        n_r = next_n_r;
    }
    
    optimumMethod = currentMethod;

    res.n_r = best_n_r;
    res.n_a = Ops::Base::FloorDiv(C, best_n_r);
    return res;
}


// ============================================================================
// 填充tilingdata
// ============================================================================

/**
 * @brief 复制bitset到指定位置
 * @param bitset 位集合
 * @param stride 步长
 * @param current_len 当前长度
 */
static void DuplicateBitset(
    std::bitset<SMALL_BLOCK_LEN_UPPER> &bitset,
    size_t stride,
    size_t current_len
)
{
    size_t copy_count = current_len;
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
    uint64_t mask[2][2],
    int maxLen
)
{
    uint64_t *mask_flat = &mask[0][0];
    std::bitset<SMALL_BLOCK_LEN_UPPER> bitset2{bitset};
    for(size_t i=0; i<4; i++) {
        uint64_t mask2 = maxLen<64 ? (maxLen>0 ? (1ULL << maxLen)-1 : 0ULL) : -1ULL;
        mask_flat[i] = (bitset2&low64).to_ullong() & mask2;
        bitset2 >>= std::numeric_limits<uint64_t>::digits;
        maxLen-=64;
    }
}

static void BitsetToMask2(
    const std::bitset<SMALL_BLOCK_LEN_UPPER> &r_coord_bitset,
    const std::bitset<SMALL_BLOCK_LEN_UPPER> &a_coord_bitset,
    uint64_t mask[][2][2],
    const int maxLen
)
{
    const std::bitset<SMALL_BLOCK_LEN_UPPER> low64{std::numeric_limits<uint64_t>::max()};
    // HACK g++/clang++
    for(size_t shift=a_coord_bitset._Find_first(), i=0;
        shift<a_coord_bitset.size();
        shift=a_coord_bitset._Find_next(shift), i++
    ) {
        BitsetToMask(low64, r_coord_bitset<<shift, mask[i], maxLen);
    }
}

static void FillMask(
    int64_t dim_e,
    int64_t s,
    const MergedDimInfo &dimInfo,
    uint64_t mask[][2][2],
    const int maxLen
)
{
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

    std::cout << "r_coord = " << r_coord_bitset << std::endl;
    std::cout << "a_coord = " << a_coord_bitset << std::endl;
    
    BitsetToMask2(r_coord_bitset, a_coord_bitset, mask, maxLen);

}

static void FillTilingInfo(
    int elementSizeT,
    const SmallBlockInfo &smallBlockInfo,
    const BigBlockInfo &bigBlockInfo,
    const MergedDimInfo &dimInfo,
    ReduceMeanWithCountTilingData *out
)
{
    ARsFAxis &axis = out->arsFAxis;
    axis.R_QAxis.dimCount=0;
    axis.A_QAxis.dimCount=0;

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

        // 从dim_e开始计算
        QAxis *coordInfo;

        if(dimInfo.isR[dim_e]) {
            coordInfo = &axis.R_QAxis;
        } else {
            coordInfo = &axis.A_QAxis;

            axis.A_QAxis.out_stride[coordInfo->dimCount] = out_stride*s;
            out_stride *= dimInfo.dim[dim_e];
        }

        // 因为不会加 dim[es] 中 i_{dim[es]} = ceil(e/s)（最后一块）的长度
        // 所以不需要特殊处理
        coordInfo->stride[coordInfo->dimCount] = stride * s;
        fa = out_stride;
        coordInfo->len[coordInfo->dimCount] = Ops::Base::CeilDiv(dimInfo.dim[dim_e], static_cast<size_t>(s));

        if(dimInfo.dim[dim_e] % s != 0) {
            // 不完整块
            axis.isAIncomplete = !dimInfo.isR[dim_e];
            axis.isRIncomplete = dimInfo.isR[dim_e];
        } else {
            axis.isAIncomplete = false;
            axis.isRIncomplete = false;
        }
        stride *= dimInfo.dim[dim_e];
        coordInfo->dimCount++;


        // 其他维
        for(size_t i=dim_e+1; i<dimInfo.dimSize; i++) {
            if(dimInfo.isR[i]) {
                coordInfo = &axis.R_QAxis;
            } else {
                coordInfo = &axis.A_QAxis;
                axis.A_QAxis.out_stride[coordInfo->dimCount] = out_stride;
                out_stride *= dimInfo.dim[i];
            }
            
            coordInfo->stride[coordInfo->dimCount] = stride;
            coordInfo->len[coordInfo->dimCount] = dimInfo.dim[i];
            coordInfo->dimCount++;

            stride *= dimInfo.dim[i];
        }


        const int kComplete = 0;
        const int kIncomplete = 1;

        const int completeLen = s;
        const int incompleteLen = dimInfo.dim[smallBlockInfo.dim_e] % smallBlockInfo.s;
        axis.sf[kComplete] = completeLen * smallBlockInfo.f;
        axis.sf[kIncomplete] = incompleteLen * smallBlockInfo.f;
        axis.sf_AlignedToVectorW = Ops::Base::CeilAlign(axis.sf[kComplete],
            VECTOR_OP_DATABLOCK_SIZE / elementSizeT);
        axis.sfa[kComplete] = completeLen * fa;
        axis.sfa[kIncomplete] = incompleteLen * fa;
        axis.sfa_AlignedToVectorW = Ops::Base::CeilAlign(axis.sfa[kComplete],
            VECTOR_OP_DATABLOCK_SIZE / elementSizeT);
        axis.f = smallBlockInfo.f;
        axis.e = dimInfo.dim[smallBlockInfo.dim_e];
        axis.s = smallBlockInfo.s;
        axis.es = axis.e / axis.s;

        FillMask(smallBlockInfo.dim_e, smallBlockInfo.s, dimInfo, axis.mask, axis.sf[0]);

        out->N_r = smallBlockInfo.N_r;
        out->N_a = smallBlockInfo.N_a;
        out->n_r = bigBlockInfo.n_r;
        out->n_a = bigBlockInfo.n_a;


    } else { //static_cast<uint64_t>(dim_e) >= dimInfo.dimSize
        // 单块归约
        const int kComplete = 0;
        const int kIncomplete = 1;

        axis.sf[kComplete] = dimInfo.totalLen;
        axis.sf[kIncomplete] = dimInfo.totalLen;
        axis.sf_AlignedToVectorW = Ops::Base::CeilAlign(dimInfo.totalLen, static_cast<size_t>(VECTOR_OP_DATABLOCK_SIZE / elementSizeT));
        axis.sfa[kComplete] = dimInfo.ylen;
        axis.sfa[kIncomplete] = dimInfo.ylen;
        axis.sfa_AlignedToVectorW = Ops::Base::CeilAlign(dimInfo.ylen, static_cast<size_t>(VECTOR_OP_DATABLOCK_SIZE / elementSizeT));
        axis.f = dimInfo.totalLen;
        axis.e = 1;
        axis.s = 1;
        axis.es = 1;

        FillMask(smallBlockInfo.dim_e, smallBlockInfo.s, dimInfo, axis.mask, axis.sf[0]);

        out->N_r = 1;
        out->N_a = 1;
        out->n_r = 1;
        out->n_a = 1;

    }
    out->ylen = dimInfo.ylen;
}

static void FillMethodATilingInfo(
    int elementSizeT,
    int64_t coreNum,
    ReduceMeanWithCountTilingData *out
)
{
    const int kSmall=0, kBigIncrement=1;
    const int kSmallRRound=0, kBigRRound=1;
    const int kSmallRCore=0, kBigRCoreIncrement=1;

    Method1BlockAxis &axis1 = out->method1BlockAxis;
    axis1.nBigARounds = Ops::Base::FloorDiv(out->N_a, out->n_a);
    axis1.nBigRRounds = Ops::Base::FloorDiv(out->N_r, out->n_r);
    axis1.nBigCores = out->n_r % coreNum;
    axis1.nBigCores = axis1.nBigCores ? axis1.nBigCores : coreNum;

    axis1.ACountForRound[kSmall] = out->N_a % out->n_a;
    axis1.ACountForRound[kSmall] = axis1.ACountForRound[0] ? axis1.ACountForRound[0] : out->n_a;
    axis1.ACountForRound[kBigIncrement] = out->n_a - axis1.ACountForRound[0];

    axis1.ACountForBigRoundAlignedToVectorW = Ops::Base::CeilAlign<int64_t>(out->n_a, VECTOR_SIZE_W / elementSizeT);

    int64_t RCountForSmallRound = (out->N_r % out->n_r);
    RCountForSmallRound = RCountForSmallRound ? RCountForSmallRound : out->n_r;

    int64_t r_ss = RCountForSmallRound / coreNum;
    int64_t r_sb = Ops::Base::CeilDiv(RCountForSmallRound, coreNum);

    int64_t RCountForBigRound = out->n_r;
    int64_t r_bs = RCountForBigRound / coreNum;
    int64_t r_bb = Ops::Base::CeilDiv(RCountForBigRound, coreNum);
    
    axis1.RCountForCore[kSmallRRound][kSmallRCore] = r_ss;
    axis1.RCountForCore[kSmallRRound][kBigRCoreIncrement] = r_sb - r_ss;
    axis1.RCountForCore[kBigRRound][kSmallRCore] = r_bs;
    axis1.RCountForCore[kBigRRound][kBigRCoreIncrement] = r_bb - r_bs;
}

// ============================================================================
// 工作空间分配
// ============================================================================

/**
 * @brief 分配工作空间
 * @param context Tiling上下文
 * @param coreNum 核心数
 * @param elementSize 元素大小
 * @return 成功返回GRAPH_SUCCESS，失败返回GRAPH_FAILED
 */
static ge::graphStatus AllocateWorkSpaceForMethodA(
    gert::TilingContext* context,
    int32_t coreNum, int elementSizeD,
    const SmallBlockInfo &smallBlockInfo,
    ReduceMeanWithCountTilingData *data
)
{
    if(coreNum<=1) {
        // 单核不涉及核间同步
        return ge::GRAPH_SUCCESS;
    }

    // 同步内存 核数 * 32Bytes * eventID_max + blockIdx_max * 32Bytes + 32Bytes
    size_t lg2_core_ceil = 0;
    for(size_t tmpCoreNum = coreNum; tmpCoreNum>0; tmpCoreNum>>=1) lg2_core_ceil++;

    size_t events = lg2_core_ceil + 1;
    size_t ib = coreNum * 32 * events + coreNum * 32 + 32;

    data->ib = ib;

    // 归约临时内存 sn_A×sn_R×sfa_Aligned × floor(coreNum/2)
    size_t sna = data->n_a;
    size_t snr = data->method1BlockAxis.RCountForCore[1][0] + data->method1BlockAxis.RCountForCore[1][1];
    size_t sfa_alignedD = Ops::Base::CeilAlign<size_t>(smallBlockInfo.sfa, VECTOR_SIZE_W/elementSizeD);
    size_t tmp = sna * snr * sfa_alignedD * Ops::Base::CeilDiv(coreNum, 2) * elementSizeD;
    
    // 如需要使用系统workspace需要调用GetLibApiWorkSpaceSize获取系统workspace的大小。
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();

    // 通过框架获取workspace的指针，GetWorkspaceSizes入参为所需workspace的块数。当前限制使用一块。
    size_t *currentWorkspace = context->GetWorkspaceSizes(1); 
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);

    // 设置总的workspace的数值大小，总的workspace空间由框架来申请并管理。
    currentWorkspace[0] = ib + tmp + sysWorkspaceSize;
std::cout << "Debug tmp calculation:" << std::endl;
std::cout << "  sna = " << sna << std::endl;
std::cout << "  snr = " << snr << std::endl;
std::cout << "  sfa = " << smallBlockInfo.sfa << std::endl;
std::cout << "  sfa_alignedD= " << sfa_alignedD << std::endl;
std::cout << "  VECTOR_SIZE_W/elementSizeD = " << VECTOR_SIZE_W/elementSizeD << std::endl;
std::cout << "  coreNum/2 = " << (coreNum/2) << std::endl;
std::cout << "  lg2_core_ceil = " << (lg2_core_ceil) << std::endl;
std::cout << "  elementSizeD = " << elementSizeD << std::endl;
std::cout << "  tmp = " << sna << " * " << snr << " * " << sfa_alignedD << " * " << (coreNum/2) << " * " << elementSizeD << " = " << tmp << std::endl;


    return ge::GRAPH_SUCCESS;
}


// ============================================================================
// Tiling 主函数
// ============================================================================

static ge::graphStatus GetCast(ge::DataType type, ge::DataType &out) {
    switch(type) {
        case ge::DT_FLOAT:
            out=ge::DT_FLOAT;
            break;
        case ge::DT_FLOAT16:
            out=ge::DT_FLOAT; //TODO
            break;
        case ge::DT_BF16:
            out=ge::DT_FLOAT16; //TODO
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
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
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
    ge::DataType dataType = context->GetInputTensor(INPUT_INDEX_X)->GetDataType();
    ge::DataType dataType2;
    OP_CHECK_IF(
        GetCast(dataType, dataType2)!= ge::GRAPH_SUCCESS,
        OP_LOGE(context, "invalid type"),
        return ge::GRAPH_FAILED
    );

    const size_t elementSizeD = GetSizeByDataType(dataType);
    const size_t elementSizeT = GetSizeByDataType(dataType2);
    SmallBlockInfo smallBlockInfo = SearchSmallBlockInfo(elementSizeT, elementSizeD, mergedDimInfo);

    // 搜索大分块
    int optimumMethod;
    // uint64_t ubSize, uint64_t elementSize1, uint64_t elementSize2, uint64_t sfa, int64_t coreNum, int64_t N_r, int64_t N_a, int &optimumMethod
    BigBlockInfo bigBlockInfo = SearchBigBlockInfo(
        ubSize, elementSizeD, elementSizeT, coreNum, smallBlockInfo, optimumMethod
    );

    coreNum = static_cast<int32_t>(std::min(bigBlockInfo.n_r, static_cast<size_t>(coreNum)));

    context->SetBlockDim(coreNum);

    
    // 计算 tilingKey
    uint64_t tilingKey = 0;
    tilingKey = GET_TPL_TILING_KEY(dataType, static_cast<uint64_t>(optimumMethod));
    context->SetTilingKey(tilingKey);


    // 输出 tiling data
    ReduceMeanWithCountTilingData* tiling = context->GetTilingData<ReduceMeanWithCountTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(
        memset_s(tiling, sizeof(ReduceMeanWithCountTilingData), 0, sizeof(ReduceMeanWithCountTilingData)) != EOK,
        OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED
    );


    FillTilingInfo(elementSizeT, smallBlockInfo, bigBlockInfo, mergedDimInfo, tiling);
    FillMethodATilingInfo(elementSizeT, coreNum, tiling);

    // 分配GlobalMemory
    if(optimumMethod == REDUCE_MEAN_WITH_COUNT_MEHOD_A) {
        OP_CHECK_IF(
            AllocateWorkSpaceForMethodA(context, coreNum, elementSizeD, smallBlockInfo, tiling) != ge::GRAPH_SUCCESS,
            OP_LOGE(context, "AllocateWorkSpace error"),
            return ge::GRAPH_FAILED
        );
    }

    OP_LOGD(context, "TileFinished");
// 输出大分块、小分块、tilingData信息用于调试
    std::cout << "=== Tiling Debug Info ===" << std::endl;
    std::cout << "SmallBlockInfo: s=" << smallBlockInfo.s 
              << ", f=" << smallBlockInfo.f 
              << ", dim_e=" << smallBlockInfo.dim_e 
              << ", N_r=" << smallBlockInfo.N_r 
              << ", N_a=" << smallBlockInfo.N_a << std::endl;
    
    std::cout << "BigBlockInfo: n_r=" << bigBlockInfo.n_r 
              << ", n_a=" << bigBlockInfo.n_a << std::endl;
    std::cout << "MergedDimInfo:" << std::endl;
    std::cout << "  dimSize: " << mergedDimInfo.dimSize << std::endl;
    std::cout << "  totalLen: " << mergedDimInfo.totalLen << std::endl;
    std::cout << "  ylen: " << mergedDimInfo.ylen << std::endl;
    
    std::cout << "  dim: [";
    for (size_t i = 0; i < mergedDimInfo.dimSize && i < MAX_DIM_SIZE_X; ++i) {
        std::cout << mergedDimInfo.dim[i];
        if (i < mergedDimInfo.dimSize - 1) std::cout << ", ";
    }
    std::cout << "]" << std::endl;
    
    std::cout << "  isR: [";
    for (size_t i = 0; i < mergedDimInfo.dimSize && i < MAX_DIM_SIZE_X; ++i) {
        std::cout << (mergedDimInfo.isR[i] ? "R" : "A");
        if (i < mergedDimInfo.dimSize - 1) std::cout << ", ";
    }
    std::cout << "]" << std::endl;
        std::cout << "========== ReduceMeanWithCountTilingData ==========" << std::endl;
    
    // ARsFAxis
    std::cout << "--- ARsFAxis ---" << std::endl;
    std::cout << "  A_QAxis.dimCount: " << (int)tiling->arsFAxis.A_QAxis.dimCount << std::endl;
    std::cout << "  A_QAxis.stride: ";
    for (int i = 0; i < tiling->arsFAxis.A_QAxis.dimCount && i < HALF_MAX_DIM_SIZE; ++i) {
        std::cout << tiling->arsFAxis.A_QAxis.stride[i] << " ";
    }
    std::cout << std::endl;
    std::cout << "  A_QAxis.len: ";
    for (int i = 0; i < tiling->arsFAxis.A_QAxis.dimCount && i < HALF_MAX_DIM_SIZE; ++i) {
        std::cout << tiling->arsFAxis.A_QAxis.len[i] << " ";
    }
    std::cout << std::endl;
    std::cout << "  A_QAxis.out_stride: ";
    for (int i = 0; i < tiling->arsFAxis.A_QAxis.dimCount && i < HALF_MAX_DIM_SIZE; ++i) {
        std::cout << tiling->arsFAxis.A_QAxis.out_stride[i] << " ";
    }
    std::cout << std::endl;
    
    std::cout << "  R_QAxis.dimCount: " << (int)tiling->arsFAxis.R_QAxis.dimCount << std::endl;
    std::cout << "  R_QAxis.stride: ";
    for (int i = 0; i < tiling->arsFAxis.R_QAxis.dimCount && i < HALF_MAX_DIM_SIZE; ++i) {
        std::cout << tiling->arsFAxis.R_QAxis.stride[i] << " ";
    }
    std::cout << std::endl;
    std::cout << "  R_QAxis.len: ";
    for (int i = 0; i < tiling->arsFAxis.R_QAxis.dimCount && i < HALF_MAX_DIM_SIZE; ++i) {
        std::cout << tiling->arsFAxis.R_QAxis.len[i] << " ";
    }
    std::cout << std::endl;
    
    std::cout << "  sf[2]: [" << tiling->arsFAxis.sf[0] << ", " << tiling->arsFAxis.sf[1] << "]" << std::endl;
    std::cout << "  sf_AlignedToVectorW: " << tiling->arsFAxis.sf_AlignedToVectorW << std::endl;
    std::cout << "  sfa[2]: [" << tiling->arsFAxis.sfa[0] << ", " << tiling->arsFAxis.sfa[1] << "]" << std::endl;
    std::cout << "  sfa_AlignedToVectorW: " << tiling->arsFAxis.sfa_AlignedToVectorW << std::endl;
    std::cout << "  f: " << tiling->arsFAxis.f << std::endl;
    std::cout << "  e: " << tiling->arsFAxis.e << std::endl;
    std::cout << "  s: " << tiling->arsFAxis.s << std::endl;
    std::cout << "  es: " << tiling->arsFAxis.es << std::endl;
    // mask 跳过打印
    std::cout << "  isAIncomplete: " << tiling->arsFAxis.isAIncomplete << std::endl;
    std::cout << "  isRIncomplete: " << tiling->arsFAxis.isRIncomplete << std::endl;
    
    // 其他成员
    std::cout << "--- Other members ---" << std::endl;
    std::cout << "  ib: " << tiling->ib << std::endl;
    std::cout << "  N_r: " << tiling->N_r << std::endl;
    std::cout << "  N_a: " << tiling->N_a << std::endl;
    std::cout << "  n_r: " << tiling->n_r << std::endl;
    std::cout << "  n_a: " << tiling->n_a << std::endl;
    std::cout << "  ylen: " << tiling->ylen << std::endl;
    
    // Method1BlockAxis
    std::cout << "--- Method1BlockAxis ---" << std::endl;
    std::cout << "  nBigARounds: " << tiling->method1BlockAxis.nBigARounds << std::endl;
    std::cout << "  nBigRRounds: " << tiling->method1BlockAxis.nBigRRounds << std::endl;
    std::cout << "  nBigCores: " << tiling->method1BlockAxis.nBigCores << std::endl;
    std::cout << "  ACountForRound[2]: [" << tiling->method1BlockAxis.ACountForRound[0] 
              << ", " << tiling->method1BlockAxis.ACountForRound[1] << "]" << std::endl;
    std::cout << "  ACountForBigRoundAlignedToVectorW: " 
              << tiling->method1BlockAxis.ACountForBigRoundAlignedToVectorW << std::endl;
    std::cout << "  RCountForCore[2][2]: [[" << tiling->method1BlockAxis.RCountForCore[0][0] 
              << ", " << tiling->method1BlockAxis.RCountForCore[0][1] << "], ["
              << tiling->method1BlockAxis.RCountForCore[1][0] << ", " 
              << tiling->method1BlockAxis.RCountForCore[1][1] << "]]" << std::endl;
    
    std::cout << "====================================================" << std::endl;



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
