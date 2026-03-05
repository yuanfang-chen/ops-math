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
 * \file reduce_sum_without_none_tiling.cpp
 * \brief tiling implementation for reduce_sum_without_none (Phase 1: AR FullLoad + FP32 only)
 */

#include "../reduce_sum_without_none_tiling.h"
#include "../../op_kernel/reduce_sum_without_none_tiling_data.h"  // 使用新的标准 C++ TilingData 定义
#include "op_api/infershape_reduce_util.h"
#include "log/log.h"
#include "platform/platform_ascendc.h"

using namespace std;
using namespace ge;
using namespace optiling;

namespace ops {

// 计算全载阈值
static uint32_t ComputeFullLoadThreshold(uint32_t typeSize)
{
    uint32_t ubSize = 192 * 1024;
    uint32_t reservedSize = 4 * 1024;
    uint32_t threshold = (ubSize - reservedSize) / (3 * typeSize + 1);
    return std::min(threshold, 10000u);
}

ge::graphStatus Tiling4ReduceSumWithoutNone(gert::TilingContext* context)
{
    std::cout << "[TILING DEBUG] Enter Tiling4ReduceSumWithoutNone" << std::endl;
    
    // 1. 获取输入信息
    auto inputShape = context->GetInputShape(0);
    std::cout << "[TILING DEBUG] Got input shape pointer: " << inputShape << std::endl;
    
    if (inputShape == nullptr) {
        std::cout << "[TILING ERROR] inputShape is nullptr" << std::endl;
        return ge::GRAPH_FAILED;
    }
    
    auto xShape = inputShape->GetOriginShape();
    std::cout << "[TILING DEBUG] Got xShape, rank = " << xShape.GetDimNum() << std::endl;
    
    auto axesTensor = context->GetInputTensor(1);
    std::cout << "[TILING DEBUG] Got axes tensor pointer: " << axesTensor << std::endl;
    
    auto attrs = context->GetAttrs();
    std::cout << "[TILING DEBUG] Got attrs pointer: " << attrs << std::endl;
    
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    bool keepDims = *(attrs->GetAttrPointer<bool>(0));
    std::cout << "[TILING DEBUG] keepDims = " << keepDims << std::endl;
    
    // 2. 解析 axes (Phase 1: 简化实现，仅支持最后一维归约)
    size_t rank = xShape.GetDimNum();
    std::cout << "[TILING DEBUG] rank = " << rank << std::endl;
    
    vector<int32_t> axes;
    
    if (axesTensor == nullptr) {
        std::cout << "[TILING DEBUG] axesTensor is nullptr" << std::endl;
    } else {
        std::cout << "[TILING DEBUG] axesTensor is not nullptr" << std::endl;
        int64_t axesShapeSize = axesTensor->GetShapeSize();
        std::cout << "[TILING DEBUG] axesShapeSize = " << axesShapeSize << std::endl;
    }
    
    if (axesTensor == nullptr || axesTensor->GetShapeSize() == 0) {
        // 空 axes：对所有轴归约
        std::cout << "[TILING DEBUG] Empty axes, reducing all dimensions" << std::endl;
        for (size_t i = 0; i < rank; ++i) {
            axes.push_back(i);
        }
    } else {
        int64_t axesNum = axesTensor->GetShapeSize();
        std::cout << "[TILING DEBUG] axesNum = " << axesNum << std::endl;
        const int32_t* axesData = axesTensor->GetData<int32_t>();
        std::cout << "[TILING DEBUG] axesData pointer = " << axesData << std::endl;
        for (int64_t i = 0; i < axesNum; ++i) {
            int32_t axis = axesData[i];
            std::cout << "[TILING DEBUG] axesData[" << i << "] = " << axis << std::endl;
            if (axis < 0) axis += rank;
            axes.push_back(axis);
        }
    }
    std::cout << "[TILING DEBUG] Parsed " << axes.size() << " axes" << std::endl;
    
    // 3. 计算 3D 抽象 (Phase 1: 仅 AR 模式)
    uint64_t A1 = 1;
    for (size_t i = 0; i < rank - 1; ++i) {
        A1 *= xShape.GetDim(i);
    }
    uint64_t R = xShape.GetDim(rank - 1);
    uint64_t A0 = 1;
    std::cout << "[TILING DEBUG] 3D abstraction: A1=" << A1 << ", R=" << R << ", A0=" << A0 << std::endl;
    
    // 4. 获取数据类型
    auto inputDesc = context->GetInputDesc(0);
    std::cout << "[TILING DEBUG] inputDesc pointer = " << inputDesc << std::endl;
    auto dtype = inputDesc->GetDataType();
    std::cout << "[TILING DEBUG] dtype = " << static_cast<int>(dtype) << std::endl;
    uint32_t typeSize = ge::GetSizeByDataType(dtype);
    std::cout << "[TILING DEBUG] typeSize = " << typeSize << std::endl;
    
    // 5. 计算全载阈值
    uint32_t fullLoadThreshold = ComputeFullLoadThreshold(typeSize);
    std::cout << "[TILING DEBUG] fullLoadThreshold = " << fullLoadThreshold << std::endl;
    
    // 6. 判定模板参数
    uint32_t PATTERN = 0;  // AR 模式
    uint32_t IS_SPLIT = (R <= fullLoadThreshold) ? 0 : 1;
    std::cout << "[TILING DEBUG] PATTERN = " << PATTERN << ", IS_SPLIT = " << IS_SPLIT << std::endl;
    
    // 7. 设置 TilingKey (Phase 1: 简化实现，使用固定 key)
    // TilingKey = dtype * 100 + PATTERN * 10 + IS_SPLIT
    uint64_t tilingKey = static_cast<uint64_t>(dtype) * 100 + PATTERN * 10 + IS_SPLIT;
    std::cout << "[TILING DEBUG] tilingKey = " << tilingKey << std::endl;
    context->SetTilingKey(tilingKey);
    std::cout << "[TILING DEBUG] SetTilingKey done" << std::endl;
    
    // 8. 设置 TilingData
    std::cout << "[TILING DEBUG] Getting TilingData..." << std::endl;
    auto tiling = context->GetTilingData<ReduceSumWithoutNoneTilingData>();
    std::cout << "[TILING DEBUG] TilingData pointer = " << tiling << std::endl;
    
    if (tiling == nullptr) {
        std::cout << "[TILING ERROR] TilingData is nullptr!" << std::endl;
        return ge::GRAPH_FAILED;
    }
    
    // 设置 TilingData（直接赋值成员变量）
    std::cout << "[TILING DEBUG] Setting TilingData..." << std::endl;
    
    tiling->a1Dim = A1;
    tiling->rDim = R;
    tiling->a0Dim = A0;
    tiling->totalLength = xShape.GetShapeSize();
    tiling->rLength = R;
    
    uint32_t rLengthAlign = ((R * typeSize + 31) / 32) * 32 / typeSize;
    tiling->rLengthAlign = rLengthAlign;
    std::cout << "[TILING DEBUG] Basic tiling data set" << std::endl;
    
    // 9. 设置多核切分参数
    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    uint32_t blockDim = ascendcPlatform.GetCoreNumAiv();
    uint32_t rowsPerCore = (A1 + blockDim - 1) / blockDim;
    
    std::cout << "[TILING DEBUG] blockDim = " << blockDim << ", rowsPerCore = " << rowsPerCore << std::endl;
    
    tiling->blockDim = blockDim;
    tiling->rowsPerCore = rowsPerCore;
    tiling->tilesPerCore = 0;
    
    // 设置归约轴信息
    tiling->axisNum = axes.size();
    for (size_t i = 0; i < axes.size() && i < 8; ++i) {
        tiling->axes[i] = static_cast<uint32_t>(axes[i]);
    }
    // 初始化剩余的 axes 元素为 0
    for (size_t i = axes.size(); i < 8; ++i) {
        tiling->axes[i] = 0;
    }
    
    // 设置其他参数
    tiling->keepDims = keepDims;
    
    // 12. 设置 block dimension
    context->SetBlockDim(blockDim);
    
    std::cout << "[TILING DEBUG] Tiling completed successfully" << std::endl;
    return GRAPH_SUCCESS;
}

}  // namespace ops

// 注册 tiling 函数
namespace optiling {

static ge::graphStatus TilingReduceSumWithoutNone(gert::TilingContext* context)
{
    return ops::Tiling4ReduceSumWithoutNone(context);
}

IMPL_OP_OPTILING(ReduceSumWithoutNone).Tiling(TilingReduceSumWithoutNone);

}  // namespace optiling
