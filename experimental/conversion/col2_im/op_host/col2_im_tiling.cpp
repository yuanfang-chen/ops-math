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
 * \file col2im_tiling.cpp
 * \brief
 */

#include "log/log.h"
#include "util/math_util.h"
#include "tiling_base/tiling_util.h"
#include "tiling_base/tiling_templates_registry.h"
#include "../op_kernel/col2_im_tiling_data.h"
#include "../op_kernel/col2_im_tiling_key.h"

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
constexpr int32_t ATTRPOS4 = 4;
constexpr int32_t ATTRPOS5 = 5;
constexpr int32_t ATTRPOS6 = 6;
constexpr uint32_t INDEXZERO = 0;
constexpr uint32_t INDEXONE = 1;
constexpr uint32_t INDEXTWO = 2;
constexpr uint32_t INDEXTHREE = 3;

struct Col2ImCompileInfo {};

static uint32_t AlignUp(uint32_t a, uint32_t b) 
{
    if (b == 0)
        return a;
    return (a + b - 1) / b * b;
}

// 获取平台信息如ubSize, coreNum
static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();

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
                                       int64_t& N, int64_t& input_channels, int64_t& L,
                                       int32_t& H, int32_t& W,
                                       int32_t& kernel_h, int32_t& kernel_w,
                                       int32_t& stride_val, int32_t& padding_val, int32_t& dilation_val,
                                       ge::DataType& dataType, uint32_t& typeSize)
{
    // 获取输入shape: [N, C*kH*kW, L]
    auto inputX = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputX);
    auto inputShapeX = EnsureNotScalar(inputX->GetStorageShape());

    auto outZ = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, outZ);

    auto dimNum = inputShapeX.GetDimNum();
    OP_CHECK_IF(dimNum != 3, 
                OP_LOGE(context, "Col2Im: input must be 3D [N, C*kH*kW, L], got dimNum=%zu", dimNum), 
                return ge::GRAPH_FAILED);

    N = inputShapeX.GetDim(0);
    input_channels = inputShapeX.GetDim(1); // C*kH*kW
    L = inputShapeX.GetDim(2); // out_H * out_W

    OP_LOGI(context, "Col2Im input shape: N=%ld, input_channels=%ld, L=%ld", N, input_channels, L);

    OP_CHECK_IF(N <= 0 || input_channels <= 0 || L <= 0,
                OP_LOGE(context, "Col2Im: invalid input shape"),
                return ge::GRAPH_FAILED);

    // 获取属性
    H = 0;
    W = 0;
    kernel_h = 2;
    kernel_w = 2;
    stride_val = 1;
    padding_val = 0;
    dilation_val = 1;

    auto attrPtr = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrPtr);

    if (attrPtr->GetInt(ATTRPOS0)) {
        H = static_cast<int32_t>(*(attrPtr->GetInt(ATTRPOS0)));
    }
    if (attrPtr->GetInt(ATTRPOS1)) {
        W = static_cast<int32_t>(*(attrPtr->GetInt(ATTRPOS1)));
    }
    if (attrPtr->GetInt(ATTRPOS2)) {
        kernel_h = static_cast<int32_t>(*(attrPtr->GetInt(ATTRPOS2)));
    }
    if (attrPtr->GetInt(ATTRPOS3)) {
        kernel_w = static_cast<int32_t>(*(attrPtr->GetInt(ATTRPOS3)));
    }
    if (attrPtr->GetInt(ATTRPOS4)) {
        stride_val = static_cast<int32_t>(*(attrPtr->GetInt(ATTRPOS4)));
    }
    if (attrPtr->GetInt(ATTRPOS5)) {
        padding_val = static_cast<int32_t>(*(attrPtr->GetInt(ATTRPOS5)));
    }
    if (attrPtr->GetInt(ATTRPOS6)) {
        dilation_val = static_cast<int32_t>(*(attrPtr->GetInt(ATTRPOS6)));
    }

    OP_CHECK_IF(H <= 0 || W <= 0 || kernel_h <= 0 || kernel_w <= 0 || 
                stride_val <= 0 || padding_val < 0 || dilation_val <= 0,
                OP_LOGE(context, "Col2Im: invalid parameters H=%d, W=%d, kernel_h=%d, kernel_w=%d, stride=%d, padding=%d, dilation=%d",
                       H, W, kernel_h, kernel_w, stride_val, padding_val, dilation_val),
                return ge::GRAPH_FAILED);

    OP_LOGI(context, "Col2Im params: H=%d, W=%d, kernel=%dx%d, stride=%d, padding=%d, dilation=%d",
           H, W, kernel_h, kernel_w, stride_val, padding_val, dilation_val);

    // dtype校验
    const std::set<ge::DataType> supportedDtype = {ge::DT_FLOAT, ge::DT_FLOAT16};
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    dataType = inputDesc->GetDataType();
    if (supportedDtype.count(dataType) == 0) {
        OP_LOGE(context, "invalid dtype");
        return ge::GRAPH_FAILED;
    }

    switch (dataType) {
        case ge::DT_FLOAT:
            typeSize = 4;
            break;
        case ge::DT_FLOAT16:
            typeSize = 2;
            break;
        default:
            OP_LOGE(context, "Col2Im: unsupported data type");
            return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

// 验证参数并计算派生值
static ge::graphStatus ValidateAndDeriveParams(gert::TilingContext* context,
                                              int64_t input_channels, int64_t L,
                                              int32_t H, int32_t W,
                                              int32_t kernel_h, int32_t kernel_w,
                                              int32_t stride_val, int32_t padding_val, int32_t dilation_val,
                                              int32_t& C, int32_t& out_H, int32_t& out_W)
{
    // 计算C
    int32_t kernel_size = kernel_h * kernel_w;
    OP_CHECK_IF(input_channels % kernel_size != 0,
                OP_LOGE(context, "Col2Im: input_channels=%ld must be divisible by kernel_size=%d",
                       input_channels, kernel_size),
                return ge::GRAPH_FAILED);
    
    C = input_channels / kernel_size;

    // 计算期望的out_H和out_W
    out_H = (H + 2 * padding_val - dilation_val * (kernel_h - 1) - 1) / stride_val + 1;
    out_W = (W + 2 * padding_val - dilation_val * (kernel_w - 1) - 1) / stride_val + 1;
    
    OP_CHECK_IF(out_H <= 0 || out_W <= 0,
                OP_LOGE(context, "Col2Im: invalid output size out_H=%d, out_W=%d", out_H, out_W),
                return ge::GRAPH_FAILED);

    int32_t expected_L = out_H * out_W;
    if (L != expected_L) {
        OP_LOGW(context, "Col2Im: L mismatch! Expected=%d, Got=%ld", expected_L, L);
    }

    OP_LOGI(context, "Col2Im derived: C=%d, out_H=%d, out_W=%d", C, out_H, out_W);
    return ge::GRAPH_SUCCESS;
}

// UB内存需求估算
static uint32_t EstimateUBUsage(int32_t pixel_num, uint32_t typeSize)
{
    // 输出缓冲区（双缓冲）+ 累加缓冲区
    uint32_t outputBytes = AlignUp(pixel_num * typeSize, BLOCK_SIZE);
    uint32_t total = BUFFER_NUM * outputBytes + outputBytes; // 额外的累加缓冲
    return total;
}

// 计算核间划分 - 按输出像素划分
static ge::graphStatus CalculateCoreDistribution(gert::TilingContext* context,
                                               uint32_t totalOutputPixels, int64_t coreNum,
                                               Col2ImTilingData& tilingData)
{
    OP_CHECK_IF(totalOutputPixels == 0,
                OP_LOGE(context, "Col2Im: totalOutputPixels is 0"),
                return ge::GRAPH_FAILED);

    int32_t basePixelsPerCore = totalOutputPixels / coreNum;
    int32_t bigCoreNum = totalOutputPixels % coreNum;
    int32_t bigCorePixels = basePixelsPerCore + 1;
    int32_t smallCorePixels = basePixelsPerCore;

    OP_LOGI(context, "Col2Im core distribution: base=%d, big_cores=%d (pixels=%d)",
           basePixelsPerCore, bigCoreNum, bigCorePixels);

    int32_t currentPixel = 0;
    for (int32_t coreId = 0; coreId < coreNum; coreId++) {
        if (coreId < bigCoreNum) {
            tilingData.core_pixel_count[coreId] = bigCorePixels;
        } else {
            tilingData.core_pixel_count[coreId] = smallCorePixels;
        }
        tilingData.core_pixel_start[coreId] = currentPixel;
        
        if (tilingData.core_pixel_count[coreId] > 0) {
            currentPixel += tilingData.core_pixel_count[coreId];
        }
    }

    // 对于未使用的核，设置默认值
    for (int32_t coreId = coreNum; coreId < MAX_USE_CORE_NUM; coreId++) {
        tilingData.core_pixel_start[coreId] = 0;
        tilingData.core_pixel_count[coreId] = 0;
    }

    return ge::GRAPH_SUCCESS;
}

// 计算核内划分参数
static ge::graphStatus CalculateIntraCorePartition(gert::TilingContext* context,
                                                 int64_t coreNum, 
                                                 const Col2ImTilingData& tilingData,
                                                 uint64_t ubSize, uint32_t typeSize,
                                                 int32_t& tilePixelNum)
{
    // 计算最大每个核处理的像素数
    int32_t maxPixelsPerCore = 0;
    for (int32_t coreId = 0; coreId < coreNum; coreId++) {
        if (tilingData.core_pixel_count[coreId] > maxPixelsPerCore) {
            maxPixelsPerCore = tilingData.core_pixel_count[coreId];
        }
    }

    // 动态调整tile大小以充分利用UB内存
    tilePixelNum = 1;
    while (tilePixelNum * 2 <= maxPixelsPerCore && 
           EstimateUBUsage(tilePixelNum * 2, typeSize) <= ubSize * 85 / 100) { // 85%阈值
        tilePixelNum *= 2;
    }

    // 确保最小tile大小
    if ((uint32_t)tilePixelNum < MIN_TILE_SIZE) {
        tilePixelNum = std::min(MIN_TILE_SIZE, static_cast<uint32_t>(maxPixelsPerCore));
    }

    OP_LOGI(context, "Col2Im tile size: tilePixelNum=%d, maxPerCore=%d", tilePixelNum, maxPixelsPerCore);
    return ge::GRAPH_SUCCESS;
}

// 计算每个核的循环参数
static void CalculateCoreLoopParams(int64_t coreNum, int32_t tilePixelNum, Col2ImTilingData& tilingData)
{
    for (int32_t coreId = 0; coreId < coreNum; coreId++) {
        if (tilingData.core_pixel_count[coreId] > 0) {
            tilingData.core_loop_times[coreId] = 
                (tilingData.core_pixel_count[coreId] + tilePixelNum - 1) / tilePixelNum;
            tilingData.core_tail_pixels[coreId] = 
                tilingData.core_pixel_count[coreId] % tilePixelNum;
            if (tilingData.core_tail_pixels[coreId] == 0) {
                tilingData.core_tail_pixels[coreId] = tilePixelNum;
            }
        } else {
            tilingData.core_loop_times[coreId] = 0;
            tilingData.core_tail_pixels[coreId] = 0;
        }
    }

    // 对于未使用的核，设置默认值
    for (int32_t coreId = coreNum; coreId < MAX_USE_CORE_NUM; coreId++) {
        tilingData.core_loop_times[coreId] = 0;
        tilingData.core_tail_pixels[coreId] = 0;
    }
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}

// Tiling分发入口
static ge::graphStatus Col2ImTilingFunc(gert::TilingContext* context)
{
    OP_LOGI(context, "Col2Im Tiling Start");

    // 1. 获取平台运行信息
    uint64_t ubSize;
    int64_t coreNum;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS, 
        OP_LOGE(context, "GetPlatformInfo error"), 
        return ge::GRAPH_FAILED);

    // 2. 获取shape、属性信息
    int64_t N, input_channels, L;
    int32_t H, W, kernel_h, kernel_w, stride_val, padding_val, dilation_val;
    ge::DataType dataType;
    uint32_t typeSize;
    OP_CHECK_IF(
        GetShapeAttrsInfo(context, N, input_channels, L, H, W, 
                         kernel_h, kernel_w, stride_val, padding_val, dilation_val,
                         dataType, typeSize) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetShapeAttrsInfo error"), 
        return ge::GRAPH_FAILED);

    // 3. 验证参数并计算派生值
    int32_t C, out_H, out_W;
    OP_CHECK_IF(
        ValidateAndDeriveParams(context, input_channels, L, H, W, 
                               kernel_h, kernel_w, stride_val, padding_val, dilation_val,
                               C, out_H, out_W) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "ValidateAndDeriveParams error"),
        return ge::GRAPH_FAILED);

    // 4. 获取WorkspaceSize信息
    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS, 
        OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);

    // 5. 初始化tiling数据
    Col2ImTilingData* tiling = context->GetTilingData<Col2ImTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(
        memset_s(tiling, sizeof(Col2ImTilingData), 0, sizeof(Col2ImTilingData)) != EOK,
        OP_LOGE(context, "set tiling data error"), 
        return ge::GRAPH_FAILED);

    // 设置基础参数
    int64_t inputElements = N * input_channels * L;
    int64_t outputElements = N * C * H * W;
    
    OP_CHECK_IF(outputElements > UINT32_MAX,
                OP_LOGE(context, "Col2Im: output elements %ld exceeds uint32 range", outputElements),
                return ge::GRAPH_FAILED);
    
    tiling->N = N;
    tiling->C = C;
    tiling->H = H;
    tiling->W = W;
    tiling->kernel_h = kernel_h;
    tiling->kernel_w = kernel_w;
    tiling->stride_val = stride_val;
    tiling->padding_val = padding_val;
    tiling->dilation_val = dilation_val;
    tiling->input_channels = input_channels;
    tiling->L = L;
    tiling->out_H = out_H;
    tiling->out_W = out_W;
    tiling->input_elements = inputElements;
    tiling->output_elements = outputElements;
    tiling->total_output_pixels = static_cast<uint32_t>(outputElements);

    // 6. 计算核间划分（按输出像素分配）
    uint32_t totalOutputPixels = static_cast<uint32_t>(outputElements);
    OP_CHECK_IF(
        CalculateCoreDistribution(context, totalOutputPixels, coreNum, *tiling) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "CalculateCoreDistribution error"),
        return ge::GRAPH_FAILED);

    // 7. 计算核内tile大小
    int32_t tilePixelNum;
    OP_CHECK_IF(
        CalculateIntraCorePartition(context, coreNum, *tiling, ubSize, typeSize, tilePixelNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "CalculateIntraCorePartition error"),
        return ge::GRAPH_FAILED);

    tiling->tile_pixel_num = tilePixelNum;

    // 8. 计算每个核的循环参数
    CalculateCoreLoopParams(coreNum, tilePixelNum, *tiling);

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
    OP_LOGI(context, "Col2Im Tiling: N=%ld, C=%d, H=%d, W=%d", N, C, H, W);
    OP_LOGI(context, "Col2Im Tiling: input_channels=%ld, L=%ld, out_H=%d, out_W=%d", 
           input_channels, L, out_H, out_W);
    OP_LOGI(context, "Col2Im Tiling: coreNum=%ld, tilePixelNum=%d", coreNum, tilePixelNum);
    OP_LOGI(context, "Col2Im Tiling Completed Successfully");
    
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForCol2Im([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

// Tiling注册入口
IMPL_OP_OPTILING(Col2Im).Tiling(Col2ImTilingFunc).TilingParse<Col2ImCompileInfo>(TilingParseForCol2Im);
} // namespace optiling