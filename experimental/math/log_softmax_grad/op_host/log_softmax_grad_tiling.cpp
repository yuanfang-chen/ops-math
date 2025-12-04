/**
 * This program is free software, you can redistribute it and/or modify it.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file log_softmax_grad_tiling.cpp
 * \brief
 */

#include "log/log.h"
#include "util/math_util.h"
#include "tiling_base/tiling_util.h"
#include "tiling_base/tiling_templates_registry.h"
#include "../op_kernel/log_softmax_grad_tiling_data.h"
#include "../op_kernel/log_softmax_grad_tiling_key.h"

namespace optiling {
using namespace ge;

struct LogSoftmaxGradCompileInfo {};

constexpr int32_t BLOCK_SIZE = 32;
constexpr int32_t UB_DIV_NUM = 5;  // 将UB总体分成几份
constexpr int32_t BUFFER_NUM = 2;
constexpr int32_t DY_IDX = 0;
constexpr int32_t X_IDX = 1;
constexpr int32_t Z_IDX = 0;

static graphStatus TilingParseForLogSoftmaxGrad([[maybe_unused]] gert::TilingParseContext* context) {
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return GRAPH_NULL_PTR);
    return GRAPH_SUCCESS;
}

static graphStatus CheckParams(const gert::TilingContext* context) {
    const auto dyShapePtr = context->GetInputShape(DY_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, dyShapePtr);
    const auto xShapePtr = context->GetInputShape(X_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShapePtr);
    const auto zShapePtr = context->GetOutputShape(Z_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, zShapePtr);
    const auto dyDescPtr = context->GetInputDesc(DY_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, dyDescPtr);
    const auto xDescPtr = context->GetInputDesc(X_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, xDescPtr);
    const auto zDescPtr = context->GetInputDesc(Z_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, zDescPtr);

    const auto dyShape = dyShapePtr->GetStorageShape();
    const auto xShape = xShapePtr->GetStorageShape();
    const auto zShape = zShapePtr->GetStorageShape();
    OP_CHECK_IF(dyShape != xShape, OP_LOGE(context, "dy and x shape must be the same"), return GRAPH_FAILED);
    OP_CHECK_IF(dyShape != zShape, OP_LOGE(context, "dy and z shape must be the same"), return GRAPH_FAILED);

    const auto dyDtype = dyDescPtr->GetDataType();
    const auto xDtype = xDescPtr->GetDataType();
    const auto zDtype = zDescPtr->GetDataType();
    OP_CHECK_IF(dyDtype != xDtype, OP_LOGE(context, "dy and x dtype must be the same"), return GRAPH_FAILED);
    OP_CHECK_IF(dyDtype != zDtype, OP_LOGE(context, "dy and z dtype must be the same"), return GRAPH_FAILED);

    return GRAPH_SUCCESS;
}

static graphStatus GetUbSizeAndCoreNum(const gert::TilingContext* context, uint64_t& ubSize, uint64_t& coreNum) {
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    coreNum = ascendcPlatform.GetCoreNum();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "Invalid coreNum, must > 0"), return GRAPH_FAILED);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "Invalid ubSize, must > 0"), return GRAPH_FAILED);
    return GRAPH_SUCCESS;
}

static graphStatus SetWorkspaceSize(const gert::TilingContext* context, const size_t usrSize = 0) {
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    // 通过框架获取workspace的指针，GetWorkspaceSizes入参为所需workspace的块数。当前限制使用一块。
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = usrSize + sysWorkspaceSize;
    return GRAPH_SUCCESS;
}

// static graphStatus GetShapeAttrsInfo(const gert::TilingContext* context, uint64_t ubSize, uint64_t& inputNum,
//                                      uint64_t& inputBytes, uint64_t& tileBlockNum, uint64_t& tileDataNum,
//                                      uint64_t& inputLengthAlgin32) {
//     OP_CHECK_IF(context == nullptr || context->GetInputShape(0) == nullptr, OP_LOGE(context, "context is nullptr"),
//                 return GRAPH_FAILED);
//     inputNum = context->GetInputShape(0)->GetStorageShape().GetShapeSize();
//     uint32_t typeLength = 0;
//     TypeUtils::GetDataTypeLength(context->GetInputDesc(0)->GetDataType(), typeLength);
//     uint64_t inputLength = inputNum * typeLength;
//     if (inputNum == 0) {
//         return GRAPH_FAILED;
//     }
//     inputBytes = inputLength / inputNum;
//     uint64_t ubDataNumber =
//         (context->GetInputDesc(0)->GetDataType() == DT_FLOAT) ? UB_DATA_NUM_FLOAT : UB_DATA_NUM_OTHER;
//     tileBlockNum = (ubSize / BLOCK_SIZE) / ubDataNumber;
//     if (inputBytes == 0) {
//         return GRAPH_FAILED;
//     }
//     tileDataNum = (tileBlockNum * BLOCK_SIZE) / inputBytes;
//     inputLengthAlgin32 = (((inputLength + BLOCK_SIZE - 1) / BLOCK_SIZE) * BLOCK_SIZE);
//     return GRAPH_SUCCESS;
// }

static graphStatus GetReduceDims(const gert::TilingContext* context, const size_t dimNum,
                                 std::set<int64_t>& reduceDims) {
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const auto axesPtr = attrs->GetListInt(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, axesPtr);
    const size_t axesSize = axesPtr->GetSize();
    OP_CHECK_IF(axesSize == 0, OP_LOGE(context, "Invalid attr 'axis', axis size is 0"), return GRAPH_FAILED);
    const int64_t* axesData = axesPtr->GetData();
    OP_CHECK_NULL_WITH_CONTEXT(context, axesData);

    for (size_t i = 0; i < axesSize; i++) {
        const auto dimVal = axesData[i] >= 0 ? axesData[i] : dimNum + axesData[i];
        OP_CHECK_IF(dimVal < 0 || dimVal >= dimNum,
                    OP_LOGE(context, "Invalid reduce dim, axesData[%zu]: %ld", i, axesData[i]), return GRAPH_FAILED);
        reduceDims.insert(dimVal);
    }

    // 如果存在多个 reduce 轴，为了符合算子语义，这些轴必须是连续的，比如 reduceDims = [3, 4, 5]
    for (auto preIter = reduceDims.begin(), curIter = preIter + 1; curIter != reduceDims.end(); ++curIter, ++preIter) {
        OP_CHECK_IF(*curIter != *preIter + 1,
                    OP_LOGE(context, "Reduce dims should be continuous, %ld != %ld + 1", *curIter, *preIter),
                    return GRAPH_FAILED);
    }

    return GRAPH_SUCCESS;
}

static graphStatus LogSoftmaxGradTilingFunc(gert::TilingContext* context) {
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return GRAPH_NULL_PTR);
    LogSoftmaxGradTilingData* tilingData = context->GetTilingData<LogSoftmaxGradTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tilingData);

    auto ret = CheckParams(context);
    OP_CHECK_IF(ret != GRAPH_SUCCESS, OP_LOGE(context, "CheckParams failed"), return GRAPH_FAILED);

    uint64_t ubSize, coreNum;
    ret = GetUbSizeAndCoreNum(context, ubSize, coreNum);
    OP_CHECK_IF(ret != GRAPH_SUCCESS, OP_LOGE(context, "GetUbSizeAndCoreNum failed"), return GRAPH_FAILED);

    // 上面的CheckParams函数会校验参数的合理性，这里无需重复校验
    const Shape& inShape = context->GetInputShape(DY_IDX)->GetStorageShape();
    const size_t dimNum = inShape.GetDimNum();
    std::vector<int64_t> reduceDims;
    ret = GetReduceDims(context, dimNum, reduceDims);
    OP_CHECK_IF(ret != GRAPH_SUCCESS, OP_LOGE(context, "GetReduceDims failed"), return GRAPH_FAILED);

    // 合并轴
    int64_t mergedDim0 = 1;
    for (size_t i = 0; i < reduceDims.front(); i++) {
        mergedDim0 *= inShape.GetDim(i);
    }
    int64_t mergedDim1 = 1;
    for (size_t i = reduceDims.front(); i < reduceDims.back(); i++) {
        mergedDim1 *= inShape.GetDim(i);
    }
    int64_t mergedDim2 = 1;
    for (size_t i = reduceDims.back(); i < dimNum; i++) {
        mergedDim2 *= inShape.GetDim(i);
    }

    coreNum = std::min(mergedDim0, coreNum);

    // 获取输入shape信息
    uint64_t inputNum, inputBytes, tileBlockNum, tileDataNum, inputLengthAlgin32;
    ret = GetShapeAttrsInfo(context, ubSize, inputNum, inputBytes, tileBlockNum, tileDataNum, inputLengthAlgin32);
    OP_CHECK_IF(ret != GRAPH_SUCCESS, OP_LOGE(context, "GetShapeAttrsInfo error"), return GRAPH_FAILED);

    // 计算每个core处理的数据块数
    uint64_t smallCoreDataNum, bigCoreDataNum, smallTailDataNum, bigTailDataNum;
    uint64_t finalSmallTileNum, finalBigTileNum, tailBlockNum;
    ret = CalculateCoreBlockNums(inputLengthAlgin32, coreNum, tileBlockNum, inputBytes, tileDataNum, smallCoreDataNum,
                                 bigCoreDataNum, smallTailDataNum, bigTailDataNum, finalSmallTileNum, finalBigTileNum,
                                 tailBlockNum);
    OP_CHECK_IF(ret != GRAPH_SUCCESS, OP_LOGE(context, "CalculateCoreBlockNums error"), return GRAPH_FAILED);
    // 设置tiling数据
    tilingData->mergedDim0 = mergedDim0;
    tilingData->mergedDim1 = mergedDim1;
    tilingData->mergedDim2 = mergedDim2;

    // 计算workspace大小
    OP_CHECK_IF(GetWorkspaceSize(context) != GRAPH_SUCCESS, OP_LOGE(context, "GetWorkspaceSize error"),
                return GRAPH_FAILED);
    uint64_t tilingKey = 0;
    tilingKey = GET_TPL_TILING_KEY(0);
    context->SetTilingKey(tilingKey);
    context->SetBlockDim(coreNum);
    return GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(LogSoftmaxGrad)
    .Tiling(LogSoftmaxGradTilingFunc)
    .TilingParse<LogSoftmaxGradCompileInfo>(TilingParseForLogSoftmaxGrad);
}  // namespace optiling
