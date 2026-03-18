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

// tiling 分发入口
static ge::graphStatus ReduceMeanWithCountTilingFunc(gert::TilingContext* context)
{
    // 获取平台运行信息
    uint64_t ubSize;
    int32_t coreNum;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS, OP_LOGE(context, "GetPlatformInfo error"),
        return ge::GRAPH_FAILED);

     // 获取输入shape信息，如果输入shape 是标量 转换为{1}，否则保持原 shape 不变
    auto inputX = context->GetInputShape(INPUT_INDEX_X);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputX);
    auto inputShapeX = Ops::Math::OpTiling::EnsureNotScalar(inputX->GetStorageShape());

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

    // 处理axes
    auto attrs = context->GetAttrs();
    auto axes = attrs->GetListInt(ATTR_INDEX_AXES);
    const size_t inputDimNum = inputShapeX.GetDimNum();
    std::array<size_t, MAX_DIM_SIZE_X> rectifiedAxes;
    
    OP_CHECK_IF(
        axes == nullptr ||
        axes->GetSize()==0,
        OP_LOGE(
            context,
            "ReduceMeanWithCount: axes cannot be empty"),
        return ge::GRAPH_FAILED);

    const size_t axesSize = axes->GetSize();
    const int64_t *axesData = axes->GetData();
    for(size_t i=0; i<axesSize; i++) {
        int64_t newAxes = axesData[i];
        if(newAxes<0) {
            newAxes+=inputDimNum;
        }
        rectifiedAxes[i] = newAxes;
    }
    std::sort(rectifiedAxes.begin(), rectifiedAxes.begin()+axesSize);
    for(size_t i=1; i<axesSize; i++) {
        OP_CHECK_IF(
            rectifiedAxes[i]==rectifiedAxes[i-1],
            OP_LOGE(
                context,
                "ReduceMeanWithCount: duplicate axes"),
            return ge::GRAPH_FAILED);
    }

    // 计算 tiling data
    ReduceMeanWithCountTilingData* tiling = context->GetTilingData<ReduceMeanWithCountTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(
        memset_s(tiling, sizeof(ReduceMeanWithCountTilingData), 0, sizeof(ReduceMeanWithCountTilingData)) != EOK,
        OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);

    // 处理归约
    int reduceDimCount=0, otherDimCount=0;
    int64_t stride=1, prodLenForRDim=1, prodLenForOtherDim=1;
    for(size_t i=inputDimNum, j=axesSize; i>0; ) {
        // 遍历归约轴
        int64_t len=1;
        int64_t currentStride = stride;
        for(; i>0 && j>0 && i-1 == rectifiedAxes[j-1]; i--, j--) {
            int64_t currentDim=inputShapeX.GetDim(i-1);
            OP_CHECK_IF(
                ge::MulOverflow(stride, currentDim, stride),
                OP_LOGE(
                    context,
                    "ReduceMeanWithCount: input size too large"),
                return ge::GRAPH_FAILED);
            OP_CHECK_IF(
                ge::MulOverflow(len, currentDim, len),
                OP_LOGE(
                    context,
                    "ReduceMeanWithCount: input size too large"),
                return ge::GRAPH_FAILED);
        }
        if(len != 1) {
            tiling->strideForRDim[reduceDimCount] = currentStride;
            tiling->lenForRDim[reduceDimCount] = len;
            prodLenForRDim *= len;
            reduceDimCount++;
        }

        // 遍历非归约轴
        len=1;
        currentStride = stride;
        for(; i>0 && (j==0 || i-1 != rectifiedAxes[j-1]); i--) {
            int64_t currentDim=inputShapeX.GetDim(i-1);
            OP_CHECK_IF(
                ge::MulOverflow(stride, currentDim, stride),
                OP_LOGE(
                    context,
                    "ReduceMeanWithCount: input size too large"),
                return ge::GRAPH_FAILED);
            OP_CHECK_IF(
                ge::MulOverflow(len, currentDim, len),
                OP_LOGE(
                    context,
                    "ReduceMeanWithCount: input size too large"),
                return ge::GRAPH_FAILED);
        }
        if(len != 1) {
            tiling->strideForOtherDim[otherDimCount] = currentStride;
            tiling->lenForOtherDim[otherDimCount] = len;
            prodLenForOtherDim *= len;
            otherDimCount++;
        }
    }

    tiling->reduceDimCount = reduceDimCount;
    tiling->otherDimCount = otherDimCount;
    tiling->prodLenForRDim = prodLenForRDim;
    tiling->prodLenForOtherDim = prodLenForOtherDim;

    const bool* keepDimsAttr = attrs->GetBool(ATTR_INDEX_KEEP_DIMS);
    tiling->keepDims = (keepDimsAttr==nullptr) ? false : (*keepDimsAttr);
    
    // 分块策略：优先使用所有核心
    int dataTypeLen = GetSizeByDataType(context->GetInputTensor(INPUT_INDEX_X)->GetDataType());
    int64_t otherDimSize;

    OP_CHECK_IF(
        ge::MulOverflow(tiling->prodLenForOtherDim, dataTypeLen, otherDimSize),
        OP_LOGE(
            context,
            "ReduceMeanWithCount: input size too large"),
        return ge::GRAPH_FAILED);
    
    int64_t warps = Ops::Base::CeilDiv<int64_t>(otherDimSize, BLOCK_SIZE_ALIGN);

    int64_t bigBlockWarps = Ops::Base::CeilDiv<int64_t>(warps, coreNum);
    int64_t smallBlockWarps = bigBlockWarps-1;
    tiling->bigBlockCount = warps - coreNum*smallBlockWarps;
    
    tiling->bigBlockLen = bigBlockWarps * (BLOCK_SIZE_ALIGN / dataTypeLen);
    tiling->smallBlockLen = tiling->bigBlockLen - (BLOCK_SIZE_ALIGN / dataTypeLen);

    context->SetBlockDim(coreNum);

    // 判断UB能不能支持一次归约
    unsigned isReduceOnce = ubSize >= static_cast<uint64_t>(bigBlockWarps) * BLOCK_SIZE_ALIGN;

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
