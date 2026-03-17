/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FIT FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file nan_sum_tiling.cpp
 * \brief nan_sum tiling 实现
 */

#include <algorithm>
#include <any>
#include <vector>

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "nan_sum_tiling.h"
#include "../op_kernel/nan_sum_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr uint32_t TYPE_SIZE_FP32 = 4;

// AR 模板全载阈值
constexpr uint32_t AR_R_THRESHOLD = 2000;

// 计算对齐后的 buffer 大小
static inline uint32_t AlignSize(uint32_t size, uint32_t alignment) {
    return ((size + alignment - 1) / alignment) * alignment;
}

// 计算 mask buffer 大小
static inline uint32_t CalcMaskBufSize(uint32_t count) {
    uint32_t byteSize = (count + 7) / 8;
    return AlignSize(byteSize, 32);
}

// 获取平台信息
static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAic();  // 使用 GetCoreNumAic 获取 AI Core 数量
    std::cout << "[tiling] GetPlatformInfo: GetCoreNumAic returned=" << coreNum << std::endl;
    // 如果 coreNum 为 0，使用默认值 1（单核运行）
    if (coreNum == 0) {
        OP_LOGE(context, "Warning: coreNum is 0, using default value 1");
        coreNum = 1;
    }
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    std::cout << "[tiling] GetPlatformInfo: ubSize=" << ubSize << std::endl;
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// 获取输入信息
static ge::graphStatus GetInputInfo(gert::TilingContext* context, uint32_t& totalLength, 
                                   uint32_t& a1Length, uint32_t& rLength, uint32_t& a0Length,
                                   ge::DataType& dataType, uint8_t& dimsCount, uint8_t* originalDims)
{
    auto inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    dataType = inputDesc->GetDataType();
    
    std::cout << "[tiling] GetInputInfo: dataType=" << dataType << std::endl;
    
    // 迭代一只支持 FP32
    if (dataType != ge::DT_FLOAT) {
        OP_LOGE(context, "NanSum: only FP32 is supported in iteration 1");
        return ge::GRAPH_FAILED;
    }
    
    int64_t dimNum = inputShape->GetStorageShape().GetDimNum();
    OP_CHECK_IF(dimNum < 1, OP_LOGE(context, "NanSum: input dimNum < 1"), return ge::GRAPH_FAILED);
    
    std::cout << "[tiling] GetInputInfo: dimNum=" << dimNum << std::endl;
    
    int64_t axis = dimNum - 1;  // 默认归约最后一个维度
    dimsCount = 1;
    
    // 从 context attrs 获取 dims 参数
    // ACLNN 层会通过 OP_PROXY().Attr() 传递参数到 Tiling 层
    auto attrs = context->GetAttrs();
    if (attrs != nullptr && attrs->GetAttrNum() > 0) {
        // 尝试获取 Tidx 属性（ACLNN 通常使用这个属性传递 dims）
        auto dimsAttr = attrs->GetAttrPointer<gert::ContinuousVector>(0);
        if (dimsAttr != nullptr && dimsAttr->GetSize() > 0) {
            const int64_t* dimsData = static_cast<const int64_t*>(dimsAttr->GetData());
            uint8_t count = static_cast<uint8_t>(dimsAttr->GetSize());
            dimsCount = (count > 1) ? count : 1;
            
            // 对 dims 进行排序（从大到小）
            std::vector<int64_t> sortedDims;
            for (uint8_t i = 0; i < count; i++) {
                int64_t dim = dimsData[i];
                if (dim < 0) {
                    dim += dimNum;
                }
                sortedDims.push_back(dim);
            }
            std::sort(sortedDims.begin(), sortedDims.end(), std::greater<int64_t>());
            
            for (uint8_t i = 0; i < dimsCount && i < 8; i++) {
                originalDims[i] = static_cast<uint8_t>(sortedDims[i]);
            }
        } else {
            originalDims[0] = static_cast<uint8_t>(axis);
        }
    } else {
        originalDims[0] = static_cast<uint8_t>(axis);
    }
    
    // 使用第一个轴进行 Tiling 计算
    // 对于多轴归约，从后向前依次归约，每次使用不同的轴
    axis = originalDims[0];
    if (axis < 0) {
        axis += dimNum;
    }
    
    rLength = inputShape->GetStorageShape().GetDim(axis);
    a0Length = 1;
    
    a1Length = 1;
    for (int64_t i = 0; i < axis; ++i) {
        a1Length *= inputShape->GetStorageShape().GetDim(i);
    }
    
    uint32_t a0Prod = 1;
    for (int64_t i = axis + 1; i < dimNum; ++i) {
        a0Prod *= inputShape->GetStorageShape().GetDim(i);
    }
    a0Length = a0Prod;
    
    totalLength = a1Length * rLength * a0Length;
    
    return ge::GRAPH_SUCCESS;
}

// 计算多核切分参数
static void CalcMultiCoreSplit(NanSumTilingData* tiling, int64_t coreNum) {
    uint32_t totalTiles = tiling->get_a1Length();
    uint32_t tilesPerCore = CeilDiv(totalTiles, static_cast<uint32_t>(coreNum));
    tiling->set_tilesPerCore(tilesPerCore);
    
    uint32_t blockDim = CeilDiv(totalTiles, tilesPerCore);
    tiling->set_blockDim(blockDim);
    
    uint32_t tailCoreTiles = (totalTiles % tilesPerCore == 0) ? 
                          tilesPerCore : (totalTiles % tilesPerCore);
    tiling->set_tailCoreTiles(tailCoreTiles);
}

// 计算全载模式参数
static void CalcFullLoadParams(NanSumTilingData* tiling) {
    uint32_t maskBufSize = CalcMaskBufSize(tiling->get_rLength());
    tiling->set_maskBufSize(maskBufSize);
    
    tiling->set_tileA0Len(1);
    tiling->set_a0Outer(1);
    
    tiling->set_rChunkSize(0);
    tiling->set_rChunkCount(0);
}

// Tiling 主函数
static ge::graphStatus NanSumTilingFunc(gert::TilingContext* context)
{
    std::cout << "[tiling] NanSumTilingFunc: entered" << std::endl;
    
    uint64_t ubSize;
    int64_t coreNum;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS, 
        OP_LOGE(context, "GetPlatformInfo error"),
        return ge::GRAPH_FAILED);
    
    std::cout << "[tiling] NanSumTilingFunc: ubSize=" << ubSize << ", coreNum=" << coreNum << std::endl;
    
    uint32_t totalLength = 0;
    uint32_t a1Length = 0;
    uint32_t rLength = 0;
    uint32_t a0Length = 0;
    ge::DataType dataType = ge::DT_FLOAT;
    uint8_t dimsCount = 1;
    uint8_t originalDims[8] = {0};
    OP_CHECK_IF(
        GetInputInfo(context, totalLength, a1Length, rLength, a0Length, dataType, dimsCount, originalDims) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetInputInfo error"), 
        return ge::GRAPH_FAILED);
    
    std::cout << "[tiling] NanSumTilingFunc: totalLength=" << totalLength 
              << ", a1Length=" << a1Length << ", rLength=" << rLength << ", a0Length=" << a0Length << std::endl;
    
    NanSumTilingData* tiling = context->GetTilingData<NanSumTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    
    tiling->set_totalLength(totalLength);
    tiling->set_a1Length(a1Length);
    tiling->set_rLength(rLength);
    tiling->set_a0Length(a0Length);
    
    tiling->set_dimsCount(dimsCount);
    tiling->set_originalDims(originalDims);
    
    // 迭代一：AR-全载分支
    tiling->set_templateType(0);
    tiling->set_loadMode(0);
    tiling->set_dtype(1);  // FP32
    
    CalcFullLoadParams(tiling);
    CalcMultiCoreSplit(tiling, coreNum);
    
    // 添加调试日志
    OP_LOGI(context->GetNodeName(), "NanSum Tiling: totalLength=%u, a1Length=%u, rLength=%u, a0Length=%u",
            totalLength, a1Length, rLength, a0Length);
    OP_LOGI(context->GetNodeName(), "NanSum Tiling: blockDim=%u, tilesPerCore=%u, maskBufSize=%u, dtype=%u",
            tiling->get_blockDim(), tiling->get_tilesPerCore(), tiling->get_maskBufSize(), tiling->get_dtype());
    OP_LOGI(context->GetNodeName(), "NanSum Tiling: dimsCount=%u, originalDims[0]=%u",
            tiling->get_dimsCount(), tiling->get_originalDims()[0]);
    
    std::cout << "[tiling] NanSumTilingFunc: setting blockDim=" << tiling->get_blockDim() << std::endl;
    context->SetBlockDim(tiling->get_blockDim());
    std::cout << "[tiling] NanSumTilingFunc: blockDim set to context" << std::endl;
    
    // 设置 TilingKey - 迭代一只支持 float
    std::cout << "[tiling] NanSumTilingFunc: calling ASCENDC_TPL_SEL_PARAM with C_DT_FLOAT" << std::endl;
    ASCENDC_TPL_SEL_PARAM(context, C_DT_FLOAT);
    std::cout << "[tiling] NanSumTilingFunc: TilingKey set" << std::endl;
    
    std::cout << "[tiling] NanSumTilingFunc: finished, returning GRAPH_SUCCESS" << std::endl;
    
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForNanSum([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(NanSum).Tiling(NanSumTilingFunc).TilingParse<NanSumCompileInfo>(TilingParseForNanSum);

} // namespace optiling
