/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2025 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Qiu Zhuang <@qiu-zhuang>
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
 * \file im2_col_tiling.cpp
 * \brief
 */

#include "log/log.h"
#include "util/math_util.h"
#include "tiling_base/tiling_util.h"
#include "tiling_base/tiling_templates_registry.h"
#include "../op_kernel/im2_col_tiling_data.h"
#include "../op_kernel/im2_col_tiling_key.h"

namespace optiling {

using namespace Ops::Math::OpTiling;

const uint32_t BLOCK_SIZE = 32;
const int32_t MAX_USE_CORE_NUM = 32;
const uint32_t MIN_TILE_SIZE = 16;
const uint32_t BUFFER_NUM = 2;
const uint32_t VEC_LEN = 8;
const uint32_t WS_SYS_SIZE = 16U * 1024U * 1024U;
constexpr int32_t ATTRPOS0 = 0;
constexpr int32_t ATTRPOS1 = 1;
constexpr int32_t ATTRPOS2 = 2;
constexpr int32_t ATTRPOS3 = 3;
constexpr uint32_t INDEXZERO = 0;
constexpr uint32_t INDEXONE = 1;
constexpr uint32_t INDEXTWO = 2;
constexpr uint32_t INDEXTHREE = 3;

struct Im2ColCompileInfo {};

static uint32_t AlignUp(uint32_t a, uint32_t b) 
{
    if (b == 0)
        return a;
    return (a + b - 1) / b * b;
}

// 获取平台信息如ubSize, coreNum
static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    // 获取ubsize coreNum
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();

    // 限制核数不超过最大值
    if (coreNum > MAX_USE_CORE_NUM) {
        coreNum = MAX_USE_CORE_NUM;
    }

    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// 获取形状和数据类型信息
static ge::graphStatus GetShapeAttrsInfo(gert::TilingContext* context, 
                                       int64_t& N, int64_t& C, int64_t& H, int64_t& W,
                                       int32_t& kernel_h, int32_t& kernel_w,
                                       int32_t& stride_val, int32_t& padding_val,
                                       ge::DataType& dataType, uint32_t& typeSize)
{
    // 获取输入shape信息
    auto inputX = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputX);
    // 如果输入shape 是标量 转换为{1}，否则保持原 shape 不变
    auto inputShapeX = EnsureNotScalar(inputX->GetStorageShape());

    auto outZ = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, outZ);

    auto dimNum = inputShapeX.GetDimNum();
    OP_CHECK_IF(dimNum < 2, OP_LOGE(context, "Im2Col: input shape dim < 2"), return ge::GRAPH_FAILED);

    // fold 高维到 batch (N)
    N = 1;
    if (dimNum == 4) {
        N = inputShapeX.GetDim(0);
    } 
    else if (dimNum >= 3) {
        N = 1;
        for (size_t i = 0; i < dimNum - 2; ++i) {
            N *= inputShapeX.GetDim(i);
        }
    }

    H = inputShapeX.GetDim(dimNum - 2);
    W = inputShapeX.GetDim(dimNum - 1);
    C = 1; // 默认
    if (dimNum >= 4) {
        C = inputShapeX.GetDim(1);
    }

    OP_CHECK_IF(N <= 0 || C <= 0 || H <= 0 || W <= 0, 
                OP_LOGE(context, "Im2Col: invalid input shape N=%ld, C=%ld, H=%ld, W=%ld", N, C, H, W), 
                return ge::GRAPH_FAILED);

    // 获取卷积参数
    kernel_h = 2;  // 默认值
    kernel_w = 2;  // 默认值
    stride_val = 1; // 默认值
    padding_val = 0; // 默认值

    auto attrPtr = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrPtr);
    
    // 获取属性值
    if (attrPtr->GetInt(ATTRPOS0)) {
        kernel_h = static_cast<int32_t>(*(attrPtr->GetInt(ATTRPOS0)));
    }
    if (attrPtr->GetInt(ATTRPOS1)) {
        kernel_w = static_cast<int32_t>(*(attrPtr->GetInt(ATTRPOS1)));
    }
    if (attrPtr->GetInt(ATTRPOS2)) {
        stride_val = static_cast<int32_t>(*(attrPtr->GetInt(ATTRPOS2)));
    }
    if (attrPtr->GetInt(ATTRPOS3)) {
        padding_val = static_cast<int32_t>(*(attrPtr->GetInt(ATTRPOS3)));
    }

    OP_CHECK_IF(kernel_h <= 0 || kernel_w <= 0 || stride_val <= 0 || padding_val < 0,
                OP_LOGE(context, "Im2Col: invalid params kernel_h=%d, kernel_w=%d, stride=%d, padding=%d",
                       kernel_h, kernel_w, stride_val, padding_val),
                return ge::GRAPH_FAILED);

    // dtype校验
    const std::set<ge::DataType> supportedDtype = {ge::DT_FLOAT, ge::DT_FLOAT16};
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    dataType = inputDesc->GetDataType();
    if (supportedDtype.count(dataType) == 0) {
        OP_LOGE(context, "invalid dtype");
        return ge::GRAPH_FAILED;
    }

    // 获取数据类型    
    switch (dataType) {
        case ge::DT_FLOAT:
            typeSize = 4;
            break;
        case ge::DT_FLOAT16:
            typeSize = 2;
            break;
        default:
            OP_LOGE(context, "Im2Col: unsupported data type");
            return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

// 计算Im2Col输出尺寸
static ge::graphStatus CalculateOutputDims(gert::TilingContext* context,
                                         int64_t H, int64_t W, int64_t C,
                                         int32_t kernel_h, int32_t kernel_w,
                                         int32_t stride_val, int32_t padding_val,
                                         int32_t& out_H, int32_t& out_W, 
                                         int32_t& L, int32_t& output_channels)
{
    out_H = (H + 2 * padding_val - kernel_h) / stride_val + 1;
    out_W = (W + 2 * padding_val - kernel_w) / stride_val + 1;
    
    OP_CHECK_IF(out_H <= 0 || out_W <= 0,
                OP_LOGE(context, "Im2Col: invalid output dims out_H=%d, out_W=%d", out_H, out_W),
                return ge::GRAPH_FAILED);
    
    L = out_H * out_W;
    output_channels = C * kernel_h * kernel_w;
    
    return ge::GRAPH_SUCCESS;
}

// UB内存需求估算
static uint32_t EstimateUBUsage(int32_t elem_num, uint32_t typeSize)
{
    // 输入数据缓存：需要缓存可能被重复访问的输入区域
    uint32_t inputBytes = AlignUp(elem_num * 4 * typeSize, BLOCK_SIZE); // 预估4倍输入数据
    // 输出数据
    uint32_t outputBytes = AlignUp(elem_num * typeSize, BLOCK_SIZE);
    // 临时数据：索引计算和工作缓存
    uint32_t workBytes = AlignUp(elem_num * sizeof(int32_t) + VEC_LEN * typeSize, BLOCK_SIZE);
    
    uint32_t total = BUFFER_NUM * (inputBytes + outputBytes) + workBytes;
    
    return total;
}

// 计算核间划分 - 大核小核分配策略
static ge::graphStatus CalculateCoreDistribution(gert::TilingContext* context,
                                               int64_t totalOutputElements, int64_t coreNum,
                                               Im2ColTilingData& tilingData)
{
    OP_CHECK_IF(totalOutputElements == 0,
                OP_LOGE(context, "Im2Col: totalOutputElements is 0"),
                return ge::GRAPH_FAILED);

    // 大核小核分配
    int32_t baseElementsPerCore = totalOutputElements / coreNum;
    int32_t bigCoreNum = totalOutputElements % coreNum; // 大核个数
    int32_t bigCoreElements = baseElementsPerCore + 1; // 大核处理的元素数
    int32_t smallCoreElements = baseElementsPerCore; // 小核处理的元素数

    // 计算每个核的元素分配
    int32_t currentElement = 0;
    for (int32_t coreId = 0; coreId < coreNum; coreId++) {
        if (coreId < bigCoreNum) {
            tilingData.core_element_count[coreId] = bigCoreElements;
        } else {
            tilingData.core_element_count[coreId] = smallCoreElements;
        }
        tilingData.core_element_start[coreId] = currentElement;
        
        if (tilingData.core_element_count[coreId] > 0) {
            currentElement += tilingData.core_element_count[coreId];
        }
    }

    // 对于未使用的核，设置默认值
    for (int32_t coreId = coreNum; coreId < MAX_USE_CORE_NUM; coreId++) {
        tilingData.core_element_start[coreId] = 0;
        tilingData.core_element_count[coreId] = 0;
    }

    return ge::GRAPH_SUCCESS;
}

// 计算核内划分参数
static ge::graphStatus CalculateIntraCorePartition(int64_t coreNum, 
                                                 const Im2ColTilingData& tilingData,
                                                 uint64_t ubSize, uint32_t typeSize,
                                                 int32_t& tileElementNum)
{
    // 计算最大每个核处理的元素数
    int32_t maxElementsPerCore = 0;
    for (int32_t coreId = 0; coreId < coreNum; coreId++) {
        if (tilingData.core_element_count[coreId] > maxElementsPerCore) {
            maxElementsPerCore = tilingData.core_element_count[coreId];
        }
    }

    // 动态调整tile大小以充分利用UB内存
    tileElementNum = 1;
    while (tileElementNum * 2 <= maxElementsPerCore && 
           EstimateUBUsage(tileElementNum * 2, typeSize) <= ubSize * 90 / 100) {
        tileElementNum *= 2;
    }

    // 确保最小tile大小
    if ((uint32_t)tileElementNum < MIN_TILE_SIZE) {
        tileElementNum = std::min(MIN_TILE_SIZE, static_cast<uint32_t>(maxElementsPerCore));
    }

    return ge::GRAPH_SUCCESS;
}

// 计算每个核的循环参数
static void CalculateCoreLoopParams(int64_t coreNum, int32_t tileElementNum, Im2ColTilingData& tilingData)
{
    for (int32_t coreId = 0; coreId < coreNum; coreId++) {
        if (tilingData.core_element_count[coreId] > 0) {
            tilingData.core_loop_times[coreId] = 
                (tilingData.core_element_count[coreId] + tileElementNum - 1) / tileElementNum;
            tilingData.core_tail_elements[coreId] = 
                tilingData.core_element_count[coreId] % tileElementNum;
            if (tilingData.core_tail_elements[coreId] == 0) {
                tilingData.core_tail_elements[coreId] = tileElementNum;
            }
        } else {
            tilingData.core_loop_times[coreId] = 0;
            tilingData.core_tail_elements[coreId] = 0;
        }
    }

    // 对于未使用的核，设置默认值
    for (int32_t coreId = coreNum; coreId < MAX_USE_CORE_NUM; coreId++) {
        tilingData.core_loop_times[coreId] = 0;
        tilingData.core_tail_elements[coreId] = 0;
    }
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = 0; // Im2Col操作通常不需要workspace
    return ge::GRAPH_SUCCESS;
}

// Tiling分发入口
static ge::graphStatus Im2ColTilingFunc(gert::TilingContext* context)
{
    // 1. 获取平台运行信息
    uint64_t ubSize;
    int64_t coreNum;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS, 
        OP_LOGE(context, "GetPlatformInfo error"), 
        return ge::GRAPH_FAILED);

    // 2. 获取shape、属性信息
    int64_t N, C, H, W;
    int32_t kernel_h, kernel_w, stride_val, padding_val;
    ge::DataType dataType;
    uint32_t typeSize;
    OP_CHECK_IF(
        GetShapeAttrsInfo(context, N, C, H, W, kernel_h, kernel_w, 
                         stride_val, padding_val, dataType, typeSize) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetShapeAttrsInfo error"), 
        return ge::GRAPH_FAILED);

    // 3. 计算输出尺寸
    int32_t out_H, out_W, L, output_channels;
    OP_CHECK_IF(
        CalculateOutputDims(context, H, W, C, kernel_h, kernel_w, 
                           stride_val, padding_val, out_H, out_W, L, output_channels) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "CalculateOutputDims error"),
        return ge::GRAPH_FAILED);

    // 计算总元素数
    int64_t inputElements = N * C * H * W;
    int64_t outputElements = N * output_channels * L;

    // 4. 获取WorkspaceSize信息
    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS, 
        OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);

    // 5. 初始化tiling数据
    Im2ColTilingData* tiling = context->GetTilingData<Im2ColTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(
        memset_s(tiling, sizeof(Im2ColTilingData), 0, sizeof(Im2ColTilingData)) != EOK,
        OP_LOGE(context, "set tiling data error"), 
        return ge::GRAPH_FAILED);

    // 设置基础参数
    tiling->N = N;
    tiling->C = C;
    tiling->H = H;
    tiling->W = W;
    tiling->kernel_h = kernel_h;
    tiling->kernel_w = kernel_w;
    tiling->stride_val = stride_val;
    tiling->padding_val = padding_val;
    tiling->out_H = out_H;
    tiling->out_W = out_W;
    tiling->L = L;
    tiling->output_channels = output_channels;
    tiling->input_elements = inputElements;
    tiling->total_output_elements = outputElements;

    // 6. 计算核间划分（大核小核策略）
    OP_CHECK_IF(
        CalculateCoreDistribution(context, outputElements, coreNum, *tiling) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "CalculateCoreDistribution error"),
        return ge::GRAPH_FAILED);

    // 7. 计算核内tile大小
    int32_t tileElementNum;
    OP_CHECK_IF(
        CalculateIntraCorePartition(coreNum, *tiling, ubSize, typeSize, tileElementNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "CalculateIntraCorePartition error"),
        return ge::GRAPH_FAILED);

    tiling->tile_element_num = tileElementNum;

    // 8. 计算每个核的循环参数
    CalculateCoreLoopParams(coreNum, tileElementNum, *tiling);

    context->SetBlockDim(coreNum);

    // 9. 设置tiling key（根据数据类型）
    uint64_t tilingKey = 0;
    if (dataType == ge::DT_FLOAT) {
        tilingKey = GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_0);
        context->SetTilingKey(tilingKey);
    } 
    else if (dataType == ge::DT_FLOAT16) {
        tilingKey = GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_1);
        context->SetTilingKey(tilingKey);
    }
    else {
        OP_LOGE(context, "Unsupported data type for tiling key");
        return ge::GRAPH_FAILED;
    }
        
    // 打印调试信息
    OP_LOGI(context, "Im2Col Tiling: N=%ld, C=%ld, H=%ld, W=%ld, kernel=%dx%d, stride=%d, padding=%d", 
           N, C, H, W, kernel_h, kernel_w, stride_val, padding_val);
    OP_LOGI(context, "Im2Col Tiling: out_H=%d, out_W=%d, L=%d, outputChannels=%d, outputElements=%ld", 
           out_H, out_W, L, output_channels, outputElements);
    OP_LOGI(context, "Im2Col Tiling: coreNum=%ld, tileElementNum=%d", coreNum, tileElementNum);
    
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForIm2Col([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

// Tiling注册入口
IMPL_OP_OPTILING(Im2Col).Tiling(Im2ColTilingFunc).TilingParse<Im2ColCompileInfo>(TilingParseForIm2Col);
} // namespace optiling