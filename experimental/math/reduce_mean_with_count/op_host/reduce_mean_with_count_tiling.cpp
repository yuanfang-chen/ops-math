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
 * \brief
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

struct ReduceMeanWithCountCompileInfo {};


static constexpr int64_t INPUT_INDEX_X = 0;
static constexpr int64_t INPUT_INDEX_COUNT = 1;
static constexpr int64_t INPUT_INDEX_COUNT_SUM = 2;

static constexpr int64_t ATTR_INDEX_AXES = 0;
static constexpr int64_t ATTR_INDEX_KEEP_DIMS = 1;

static constexpr int64_t OUTPUT_INDEX_Y = 0;

static constexpr size_t MAX_DIM_SIZE_X = 64;

// 获取平台信息如ubSize, coreNum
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

// 检查输入，获取shape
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
    auto outShapeY = Ops::Math::OpTiling::EnsureNotScalar(outY->GetStorageShape());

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


struct MergedDimInfo {
    size_t dimSize=0;
    std::array<size_t, MAX_DIM_SIZE_X> dim;
    std::array<bool, MAX_DIM_SIZE_X> isR;
};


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
    size_t newDimSize = 0;
    for(size_t i=0; i<out.dimSize; ) {
        size_t len=out.dim[i];
        int k=i++;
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
        newDimSize++;
    }
    out.dimSize = newDimSize;

    return ge::GRAPH_SUCCESS;
}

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
        OP_LOGD(
            "ReduceMeanWithCount",
            "vectorScore = %f",
            vectorScore
        );
    }

    return vectorScore * e*F;
}

template <bool isTune = false>
static double CalcCacheScore(int64_t F, int64_t e, size_t elementSize)
{
    double cacheScore = 1.0 / static_cast<double>(
        Ops::Base::CeilAlign<int64_t>(e*F, CACHE_LINE_SIZE/elementSize)
    );

    if constexpr (isTune) {
        OP_LOGD(
            "ReduceMeanWithCount",
            "cacheScore = %f",
            cacheScore
        );
    }

    return cacheScore * e*F;
}

static void SearchS(
    double cacheScore,
    size_t elementSize,
    const int smallBlockLenUpper,
    const int smallBlockLenLower,
    int64_t now_F,
    size_t e,
    double &maxScore, int64_t &res_F, int64_t &res_dim_e, int64_t &res_s
)
{
    // 搜索 s
    // s*now_F >= smallBlockLenLower
    // now_F <= smallBlockLenUpper，所以 now_s >= 1
    int64_t now_s = Ops::Base::CeilDiv<int64_t>(smallBlockLenLower, now_F);

    // s*now_F <= smallBlockLenUpper
    const int64_t s_upper = std::min<int64_t>(
        Ops::Base::FloorDiv<int64_t>(smallBlockLenUpper, now_F),
        std::max<int64_t>(e/2,1)
    );

    for(; now_s < s_upper; now_s++) {
        double vectorScore = CalcVectorScore(now_s, now_F, e, elementSize);
        double totalScore = cacheScore + vectorScore;
        if(totalScore >= maxScore) {
            // 同样的分数尽量选更大的小块，因为小块归约成本较大
            maxScore = totalScore;
            res_F = now_F;
            res_dim_e = e;
            res_s = now_s;
        }
    }
}

// 复制bitset到所有 i*stride 的位置，i从0取到current_len-1
static void DuplicateBitset(
    std::bitset<SMALL_BLOCK_LEN_UPPER> &bitset,
    size_t stride,
    size_t current_len
)
{
    size_t copy_count = current_len-1;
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
    uint64_t mask[2][2]
)
{
    uint64_t *mask_flat = &mask[0][0];
    std::bitset<SMALL_BLOCK_LEN_UPPER> bitset2{bitset};
    for(size_t i=0; i<4; i++) {
        mask_flat[i] = (bitset2&low64).to_ullong();
        bitset2 >>= std::numeric_limits<uint64_t>::digits;
    }
}

static void BitsetToMask2(
    const std::bitset<SMALL_BLOCK_LEN_UPPER> &r_coord_bitset,
    const std::bitset<SMALL_BLOCK_LEN_UPPER> &a_coord_bitset,
    uint64_t &lenForACoords,
    uint64_t mask[][2][2]
)
{
    lenForACoords = a_coord_bitset.count();
    const std::bitset<SMALL_BLOCK_LEN_UPPER> low64{std::numeric_limits<uint64_t>::max()};
    // HACK g++/clang++
    for(size_t shift=a_coord_bitset._Find_first(), i=0;
        shift<a_coord_bitset.size();
        shift=a_coord_bitset._Find_next(i), i++
    ) {
        BitsetToMask(low64, r_coord_bitset<<shift, mask[i]);
    }
}

static void FillMask(
    int64_t dim_e,
    int64_t s,
    const MergedDimInfo &dimInfo,
    uint64_t &lenForACoords,
    uint64_t mask[][2][2]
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
    
    BitsetToMask2(r_coord_bitset, a_coord_bitset, lenForACoords, mask);

}

static void FillBlockCoordInfo(
    int64_t dim_e,
    int64_t s,
    const MergedDimInfo &dimInfo,
    ReduceMeanWithCountTilingData *out
)
{
    out->bigBlockRCoordInfo.dimCount=0;
    out->bigBlockRCoordInfo.step0=1;

    out->bigBlockACoordInfo.dimCount=0;
    out->bigBlockACoordInfo.step0=1;

    int64_t n_R=1, n_A=1;

    size_t stride = 1;
    if(static_cast<uint64_t>(dim_e) < dimInfo.dimSize) {
        // 存在大块坐标
        for(size_t i=0; i < static_cast<uint64_t>(dim_e); i++) {
            stride *= dimInfo.dim[i];
        }

        DimCoordInfo *coordInfo;

        if(dimInfo.isR[dim_e]) {
            n_R *= Ops::Base::CeilDiv<int64_t>(dimInfo.dim[dim_e], s);
            coordInfo = &out->bigBlockRCoordInfo;
        } else {
            n_A *= Ops::Base::CeilDiv<int64_t>(dimInfo.dim[dim_e], s);
            coordInfo = &out->bigBlockACoordInfo;
        }

        coordInfo->stride[coordInfo->dimCount] = stride;
        coordInfo->len[coordInfo->dimCount] = dimInfo.dim[dim_e];
        coordInfo->step0 = s;
        coordInfo->dimCount++;

        stride *= dimInfo.dim[dim_e];

        // 其他维
        for(size_t i=dim_e+1; i<dimInfo.dimSize; i++) {
            if(dimInfo.isR[dim_e]) {
                n_R *= dimInfo.dim[i];
                coordInfo = &out->bigBlockRCoordInfo;
            } else {
                n_A *= dimInfo.dim[i];
                coordInfo = &out->bigBlockACoordInfo;
            }
            
            coordInfo->stride[coordInfo->dimCount] = stride;
            coordInfo->len[coordInfo->dimCount] = dimInfo.dim[i];
            coordInfo->dimCount++;

            stride *= dimInfo.dim[i];
        }

    } else {
        // 一小块处理完成，不处理大块坐标
    }

    out->n_R = n_R;
    out->n_A = n_A;
}

static ge::graphStatus SearchSmallBlocksDimInfo(
    size_t elementSize,
    const MergedDimInfo &dimInfo,
    ReduceMeanWithCountTilingData *out
)
{
    int64_t next_F=1;
    double maxScore = -1;
    int64_t res_F=1, res_dim_e=dimInfo.dimSize, res_s=1;

    // 搜索 F、dim_e、s
    const int smallBlockLenUpper = SMALL_BLOCK_SIZE_UPPER / elementSize;
    const int smallBlockLenLower = SMALL_BLOCK_SIZE_LOWER / elementSize;

    for(size_t i=0, e=dimInfo.dim[i]; i<dimInfo.dimSize && next_F <= smallBlockLenUpper; i++) {
        int64_t now_F = next_F;
        e = dimInfo.dim[i];
        next_F*=e;
        if (next_F < smallBlockLenLower) {
            continue;
        }

        // 搜索s
        double cacheScore = CalcCacheScore(now_F, e, elementSize);
        SearchS(cacheScore, elementSize, smallBlockLenUpper, smallBlockLenLower,
            now_F, e, maxScore, res_F, res_dim_e, res_s);
    }
    if(next_F<=smallBlockLenUpper) {
        // 搜索s，此时 i>=dimInfo.dimSize，整个张量都在UB中
        int64_t now_F = next_F;
        size_t e=1;
        double cacheScore = CalcCacheScore(now_F, e, elementSize);
        SearchS(cacheScore, elementSize, smallBlockLenUpper, smallBlockLenLower,
            now_F, e, maxScore, res_F, res_dim_e, res_s);
    }

    out->s = res_s;
    out->smallBlockLen = res_s * res_F;
    
    // mask已经清空过了
    FillMask(res_dim_e, res_s, dimInfo, out->lenForACoords, out->mask);

    FillBlockCoordInfo(res_dim_e, res_s, dimInfo, out);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus SearchBigBlocksTileInfo(
    uint64_t ubSize,
    ReduceMeanWithCountTilingData *out
)
{
    // TODO 计算 C
    // 需要完成核函数
    int64_t C=128;
    
    //直接取
    int64_t n_R = out->n_R;
    int64_t n_A = out->n_A;

    out->tileLenR = std::min(n_R, C);
    out->tileLenA = std::min(n_A, Ops::Base::FloorDiv(C, out->tileLenR));
}


// tiling 分发入口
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

    // 处理 tiling data
    ReduceMeanWithCountTilingData* tiling = context->GetTilingData<ReduceMeanWithCountTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(
        memset_s(tiling, sizeof(ReduceMeanWithCountTilingData), 0, sizeof(ReduceMeanWithCountTilingData)) != EOK,
        OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED
    );

    // 搜索小分块
    const size_t elementSize = GetSizeByDataType(context->GetInputTensor(INPUT_INDEX_X)->GetDataType());
    OP_CHECK_IF(
        SearchSmallBlocksDimInfo(elementSize, mergedDimInfo, tiling) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "SearchBlocksDimInfo error"),
        return ge::GRAPH_FAILED
    );

    // 搜索大分块
    
    

    tiling->reduceDimCount = reduceDimCount;
    tiling->otherDimCount = otherDimCount;
    tiling->prodLenForRDim = prodLenForRDim;
    tiling->prodLenForOtherDim = prodLenForOtherDim;

    const bool* keepDimsAttr = attrs->GetBool(ATTR_INDEX_KEEP_DIMS);
    tiling->keepDims = (keepDimsAttr==nullptr) ? false : (*keepDimsAttr);
    
    // 分块策略：优先使用所有核心
    
    const int vectorElementCounts = VECTOR_SIZE_ALIGN / dataTypeLen;

    // 计算单次搬运占用LocalTensor元素个数
    tiling->burstLen = Ops::Base::CeilAlign<int64_t>(tiling->lenForRDim[0], vectorElementCounts);

    // 计算一轮搬运input元素个数
    tiling->tileLength = Ops::Base::FloorAlign<int64_t>(LOCAL_TENSOR_SIZE / dataTypeLen, tiling->burstLen);

    
    int64_t totalBursts = Ops::Base::CeilDiv<int64_t>(otherDimCount, tiling->tileLength);

    int64_t bigBlockBursts = Ops::Base::CeilDiv<int64_t>(totalBursts, coreNum);
    int64_t smallBlockBursts = bigBlockBursts-1;
    tiling->bigBlockCount = totalBursts - coreNum*smallBlockBursts;
    
    tiling->bigBlockLen = bigBlockBursts * (VECTOR_SIZE_ALIGN / dataTypeLen);
    tiling->smallBlockLen = tiling->bigBlockLen - (VECTOR_SIZE_ALIGN / dataTypeLen);

    context->SetBlockDim(coreNum);
    

    // 判断UB能不能支持一次归约
    unsigned isReduceOnce = ubSize >= static_cast<uint64_t>(bigBlockBursts) * VECTOR_SIZE_ALIGN;

    // 非一次归约的情况下，需要分配workspace
    if(!isReduceOnce) {
        //TODO
    }
    
    // 计算 tilingKey
    uint64_t tilingKey = 0;
    tilingKey = GET_TPL_TILING_KEY(dataType, isReduceOnce);
    context->SetTilingKey(tilingKey);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForReduceMeanWithCount([[maybe_unused]] gert::TilingParseContext* context)
{   
    // AscendC 算子可以直接返回SUCCESS提升性能，硬件信息可在运行时获取
    return ge::GRAPH_SUCCESS;
}

// tiling注册入口.
IMPL_OP_OPTILING(ReduceMeanWithCount).Tiling(ReduceMeanWithCountTilingFunc).TilingParse<ReduceMeanWithCountCompileInfo>(TilingParseForReduceMeanWithCount);
} // namespace optiling
