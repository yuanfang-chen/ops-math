/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2025 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):

 * - Cao Xiaojuan <@c15503545287>
 * - Su Tonghua <@sutonghua>
 *
 * This program is free software: you can redistribute it and/or modify it.
 * Licensed under the CANN Open Software License Agreement Version 2.0 (the "License").
 * You may not use this file except in compliance with the License.
 * See the LICENSE file at the root of the repository for the full text of the License.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTIES OF ANY KIND, EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*!
 * \file slice_v3_tiling.cpp
 * \brief
 */

#include "log/log.h"
#include "util/math_util.h"
#include "tiling_base/tiling_util.h"
#include "tiling_base/tiling_templates_registry.h"
#include "../op_kernel/slice_v3_tiling_data.h"
#include "../op_kernel/slice_v3_tiling_key.h"

namespace optiling {
constexpr uint32_t WS_SYS_SIZE = 512U;
constexpr uint32_t RESERVED_BYTES = 512U;
static void ComputeCumShape(const std::vector<int64_t>& shape, int64_t* cumShape) {
    int n = shape.size();
    if (n == 0) return;
    
    // The innermost dimension is contiguous, with a length of 1
    cumShape[n - 1] = 1; 
    for (int i = n - 2; i >= 0; i--) {
        // cumShape[i] represents the total number of elements after dimension i
        cumShape[i] = cumShape[i + 1] * shape[i + 1]; 
    }
}


struct SliceV3CompileInfo {};
const uint32_t BLOCK_SIZE = 32;


static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    auto ascendcPlatform = platform_ascendc:: PlatformAscendC(context->GetPlatformInfo());
    uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE + sysWorkspaceSize;
    return ge::GRAPH_SUCCESS;
}
static ge::graphStatus GetShapeAttrsInfo(gert::TilingContext* context, int64_t& totalIdx, ge::DataType& dataType)
{
    
    auto inputX = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputX);
    totalIdx = inputX->GetStorageShape().GetShapeSize();
    
    // dtype校验
    const std::set<ge::DataType> supportedDtype = {ge::DT_FLOAT, ge::DT_INT32,       // int32对应12种数据类型
                ge::DT_FLOAT16, ge::DT_INT16,
                ge::DT_BF16,ge::DT_INT8, ge::DT_UINT8};
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    dataType = inputDesc->GetDataType();
    if (supportedDtype.count(dataType) == 0) {
        OP_LOGE(context, "invalid dtype");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}
// tiling 分发入口

static ge::graphStatus SliceV3TilingFunc(gert::TilingContext* context)
{
    SliceV3TilingData tiling; 
    uint64_t ubSize;
    auto plat = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    plat.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    uint32_t coreNum = plat.GetCoreNum();
    
    // 3. workspace
    OP_CHECK_IF(GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetWorkspaceSize error"), return ge::GRAPH_FAILED);

    int64_t totalIdx = 0;
    ge::DataType dataType;
    OP_CHECK_IF(GetShapeAttrsInfo(context, totalIdx, dataType) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetShapeAttrsInfo error"), return ge::GRAPH_FAILED);

    // 1. Get basic information
    uint32_t dim = context->GetInputShape(0)->GetStorageShape().GetDimNum();

    tiling.dim = static_cast<int64_t>(dim);

    uint32_t typeLength = 0;
    ge::TypeUtils::GetDataTypeLength(context->GetInputDesc(0)->GetDataType(), typeLength);
  
    if (typeLength == 0) typeLength = 4; 
    
    if (typeLength == 0) {
        return ge::GRAPH_FAILED;
    }

    // 2. Get begin and size (SliceV3 parameters)
    auto beginTensor = context->GetInputTensor(1);
    auto sizeTensor = context->GetInputTensor(2);
    

    std::vector<int64_t> begin_vec(dim), size_vec(dim);
    std::memcpy(begin_vec.data(), beginTensor->GetData<int64_t>(), dim * sizeof(int64_t));
    std::memcpy(size_vec.data(), sizeTensor->GetData<int64_t>(), dim * sizeof(int64_t));
    

    for (uint32_t i = 0; i < dim; ++i) {
        tiling.begin[i] = begin_vec[i];
    }
    

    std::vector<int64_t> inputDims(dim), outputDims(dim);
    for (uint32_t i = 0; i < dim; ++i) {
        inputDims[i] = context->GetInputShape(0)->GetStorageShape().GetDim(i);
        outputDims[i] = size_vec[i]; 
    }


    ComputeCumShape(inputDims, tiling.inputCumShape);
    ComputeCumShape(outputDims, tiling.outputCumShape);


    int64_t totalBlocks = 1;
    for (uint32_t i = 0; i < dim - 1; ++i) {
        if (outputDims[i] > 0) {
            totalBlocks *= outputDims[i];
        } else {
            totalBlocks = 0; 
            break;
        }
    }
    
    // lastDimSize: Size of the innermost dimension (row length)
    int64_t lastDimSize = (dim > 0 && outputDims[dim - 1] > 0) ? 
                          outputDims[dim - 1] : 0; 
    

    uint32_t useCoreNum = std::min((uint32_t)totalBlocks, coreNum);
    useCoreNum = std::max(useCoreNum, 1u); 
    
    if (totalBlocks == 0) {
        useCoreNum = 1; 
    }
    context->SetBlockDim(useCoreNum);
    
 
    uint64_t availUb = (ubSize * 9 / 10) / 2;
    

    uint32_t alignNum = BLOCK_SIZE / typeLength;
    if (alignNum == 0) alignNum = 1;

    uint32_t maxTileElements = static_cast<uint32_t>(availUb / typeLength);

    uint32_t alignedMaxTileElements = 0;
    if (maxTileElements >= alignNum) {
        alignedMaxTileElements = maxTileElements & (~(alignNum - 1));
    } else {

        alignedMaxTileElements = maxTileElements;
    }
    if (alignedMaxTileElements == 0) {
        alignedMaxTileElements = alignNum;
    }

        int64_t tileDataNum = 1; 

    if (lastDimSize == 0) {
        tileDataNum = 1;
    } else if (static_cast<uint32_t>(lastDimSize) <= alignedMaxTileElements) {
        tileDataNum = lastDimSize;
    } else {

        tileDataNum = alignedMaxTileElements;
    }


    if (tileDataNum > 0 && tileDataNum < static_cast<int64_t>(alignNum)) {
        tileDataNum = alignNum;
    }

    tiling.outerLoopNum = totalBlocks / useCoreNum;
    tiling.tailCoreNum = totalBlocks % useCoreNum; 


    tiling.tileDataNum = tileDataNum;
    tiling.lastDimSize = lastDimSize;
    

    if (context->GetRawTilingData()->GetCapacity() < sizeof(SliceV3TilingData)) {
         OP_LOGE(context->GetNodeName(), "Tiling data buffer capacity is too small.");
         return ge::GRAPH_FAILED;
    }
    std::memcpy(context->GetRawTilingData()->GetData(), &tiling, sizeof(SliceV3TilingData));
    context->GetRawTilingData()->SetDataSize(sizeof(SliceV3TilingData));
 
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForSliceV3([[maybe_unused]] gert::TilingParseContext* context)
{   
    return ge::GRAPH_SUCCESS;
}


// tiling注册入口.
IMPL_OP_OPTILING(SliceV3).Tiling(SliceV3TilingFunc).TilingParse<SliceV3CompileInfo>(TilingParseForSliceV3);
} // namespace optiling
