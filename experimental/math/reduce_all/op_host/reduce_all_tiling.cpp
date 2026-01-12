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
 * \file reduce_all_tiling.cpp
 * \brief ReduceAll tiling calculation
 * 
 * Tiling 策略:
 * 1. 将任意维度张量重新解释为 [outerSize, reduceSize, innerSize]
 * 2. 根据访存模式选择 CopyIn/CopyOut 方式
 * 3. 根据 reduceSize 与 tile 容量的关系选择计算模式
 * 4. 按输出元素数量进行多核划分
 */

#include "log/log.h"
#include "util/math_util.h"
#include "tiling_base/tiling_util.h"
#include "tiling/platform/platform_ascendc.h"
#include "register/op_impl_registry.h"
#include "tiling_base/tiling_templates_registry.h"
#include "../op_kernel/reduce_all_tiling_data.h"
#include "../op_kernel/reduce_all_tiling_key.h"

namespace optiling {

using namespace Ops::Math::OpTiling;

// ========== 常量定义 ==========
constexpr uint32_t BLOCK_SIZE = 32U;           // 32B 对齐
constexpr uint32_t BUFFER_NUM = 2U;            // Ping-Pong buffer
constexpr uint32_t RESERVED_UB_SIZE = 8 * 1024; // UB 固定预留 8KB

// ========== 访存模式 (运行时通过 tilingData 传递) ==========
constexpr uint32_t REDUCE_ALL_MEM_CONTIGUOUS = 0;
constexpr uint32_t REDUCE_ALL_MEM_STRIDED    = 1;
constexpr uint32_t REDUCE_ALL_MEM_ARBITRARY  = 2;

// ========== 计算模式 (运行时通过 tilingData 传递) ==========
constexpr uint32_t REDUCE_ALL_COMPUTE_BATCH        = 0;
constexpr uint32_t REDUCE_ALL_COMPUTE_LARGE_SINGLE = 1;

struct ReduceAllCompileInfo {};

/**
 * @brief 从输入 tensor 读取 axes 数据
 */
static ge::graphStatus ReadAxesFromInput(
    gert::TilingContext* context,
    const gert::Shape& inputShape,
    std::vector<int64_t>& normalizedAxes)
{
    // 获取 axes 输入 tensor
    auto axesTensor = context->GetInputTensor(1);
    OP_CHECK_IF(axesTensor == nullptr, OP_LOGE(context, "axes tensor is nullptr"), return ge::GRAPH_FAILED);

    const gert::StorageShape* axesShape = context->GetInputShape(1);
    OP_CHECK_IF(axesShape == nullptr, OP_LOGE(context, "axes shape is nullptr"), return ge::GRAPH_FAILED);

    int64_t axesNum = 1;
    for (size_t i = 0; i < axesShape->GetStorageShape().GetDimNum(); i++) {
        axesNum *= axesShape->GetStorageShape().GetDim(i);
    }

    int64_t rank = static_cast<int64_t>(inputShape.GetDimNum());
    normalizedAxes.clear();
    normalizedAxes.reserve(axesNum);

    // 获取 axes 的数据类型
    ge::DataType axesDtype = context->GetInputDesc(1)->GetDataType();

    if (axesDtype == ge::DT_INT32) {
        const int32_t* axesData = axesTensor->GetData<int32_t>();
        for (int64_t i = 0; i < axesNum; i++) {
            int64_t axis = static_cast<int64_t>(axesData[i]);
            if (axis < 0) {
                axis += rank;
            }
            OP_CHECK_IF(axis < 0 || axis >= rank,
                OP_LOGE(context, "axis %ld out of range [0, %ld)", axis, rank),
                return ge::GRAPH_FAILED);
            normalizedAxes.push_back(axis);
        }
    } else if (axesDtype == ge::DT_INT64) {
        const int64_t* axesData = axesTensor->GetData<int64_t>();
        for (int64_t i = 0; i < axesNum; i++) {
            int64_t axis = axesData[i];
            if (axis < 0) {
                axis += rank;
            }
            OP_CHECK_IF(axis < 0 || axis >= rank,
                OP_LOGE(context, "axis %ld out of range [0, %ld)", axis, rank),
                return ge::GRAPH_FAILED);
            normalizedAxes.push_back(axis);
        }
    } else {
        OP_LOGE(context, "Unsupported axes dtype");
        return ge::GRAPH_FAILED;
    }

    // 排序并去重
    std::sort(normalizedAxes.begin(), normalizedAxes.end());
    normalizedAxes.erase(std::unique(normalizedAxes.begin(), normalizedAxes.end()),
                         normalizedAxes.end());

    return ge::GRAPH_SUCCESS;
}

/**
 * @brief 计算 outerSize, reduceSize, innerSize
 * 将任意维度张量重新解释为三维张量
 */
static ge::graphStatus ComputeLogicalShape(
    [[maybe_unused]] gert::TilingContext* context,
    const gert::Shape& shape,
    const std::vector<int64_t>& axes,
    int64_t& outerSize,
    int64_t& reduceSize,
    int64_t& innerSize)
{
    int64_t rank = static_cast<int64_t>(shape.GetDimNum());

    outerSize = 1;
    reduceSize = 1;
    innerSize = 1;

    if (axes.empty()) {
        // 没有指定 axes，则所有维度都是 reduce 维度（全归约）
        for (int64_t i = 0; i < rank; i++) {
            reduceSize *= shape.GetDim(i);
        }
        return ge::GRAPH_SUCCESS;
    }

    int64_t minAxis = axes.front();
    int64_t maxAxis = axes.back();

    // 计算 outerSize: axes 之前的维度乘积
    for (int64_t i = 0; i < minAxis; i++) {
        outerSize *= shape.GetDim(i);
    }

    // 计算 reduceSize: axes 中的维度乘积
    for (int64_t axis : axes) {
        reduceSize *= shape.GetDim(axis);
    }

    // 计算 innerSize: axes 之后的维度乘积
    for (int64_t i = maxAxis + 1; i < rank; i++) {
        innerSize *= shape.GetDim(i);
    }

    return ge::GRAPH_SUCCESS;
}

/**
 * @brief 判断访存模式
 */
static uint32_t DetermineMemoryMode(
    const gert::Shape& shape,
    const std::vector<int64_t>& axes,
    [[maybe_unused]] int64_t innerSize)
{
    if (axes.empty()) {
        return REDUCE_ALL_MEM_CONTIGUOUS;
    }

    // 检查 axes 是否连续
    bool isContiguous = true;
    for (size_t i = 1; i < axes.size(); i++) {
        if (axes[i] != axes[i - 1] + 1) {
            isContiguous = false;
            break;
        }
    }

    // 如果 axes 包含最后一维且连续，使用连续访存
    int64_t rank = static_cast<int64_t>(shape.GetDimNum());
    if (isContiguous && axes.back() == rank - 1) {
        return REDUCE_ALL_MEM_CONTIGUOUS;
    }

    // 如果 axes 连续但不在最后，使用跳步访存
    if (isContiguous) {
        return REDUCE_ALL_MEM_STRIDED;
    }

    // 其他情况使用任意访存
    return REDUCE_ALL_MEM_ARBITRARY;
}

/**
 * @brief 获取平台信息
 */
static ge::graphStatus GetPlatformInfo(
    gert::TilingContext* context,
    uint64_t& ubSize,
    int64_t& coreNum)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    coreNum = ascendcPlatform.GetCoreNum();

    OP_CHECK_IF(coreNum <= 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(ubSize <= 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

/**
 * @brief 获取 workspace 大小
 */
static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();

    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = sysWorkspaceSize;

    return ge::GRAPH_SUCCESS;
}

/**
 * @brief 计算 tiling key (只有 int8 一种类型)
 */
static uint64_t ComputeTilingKey()
{
    return GET_TPL_TILING_KEY(REDUCE_ALL_KEY_INT8);
}

/**
 * @brief TilingParse 函数
 */
static ge::graphStatus TilingParseForReduceAll([[maybe_unused]] gert::TilingParseContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

/**
 * @brief Tiling 主函数
 */
static ge::graphStatus ReduceAllTilingFunc(gert::TilingContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);

    // 获取 tiling 数据
    ReduceAllTilingData* tiling = context->GetTilingData<ReduceAllTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(
        memset_s(tiling, sizeof(ReduceAllTilingData), 0, sizeof(ReduceAllTilingData)) != EOK,
        OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);

    // ========== 获取输入信息 ==========
    const gert::StorageShape* inputShape = context->GetInputShape(0);
    OP_CHECK_IF(inputShape == nullptr, OP_LOGE(context, "input shape is nullptr"), return ge::GRAPH_FAILED);
    const gert::Shape& shape = inputShape->GetStorageShape();

    // int8 类型大小
    constexpr uint32_t typeSize = sizeof(int8_t);

    // ========== 从输入 tensor 读取 axes ==========
    std::vector<int64_t> normalizedAxes;
    ge::graphStatus ret = ReadAxesFromInput(context, shape, normalizedAxes);
    OP_CHECK_IF(ret != ge::GRAPH_SUCCESS, OP_LOGE(context, "ReadAxesFromInput failed"), return ge::GRAPH_FAILED);

    // ========== 计算逻辑形状 ==========
    int64_t outerSize, reduceSize, innerSize;
    ret = ComputeLogicalShape(context, shape, normalizedAxes, outerSize, reduceSize, innerSize);
    OP_CHECK_IF(ret != ge::GRAPH_SUCCESS, OP_LOGE(context, "ComputeLogicalShape failed"), return ge::GRAPH_FAILED);

    int64_t outputSize = outerSize * innerSize;

    // ========== 获取平台信息 ==========
    uint64_t ubSize;
    int64_t maxCoreNum;
    ret = GetPlatformInfo(context, ubSize, maxCoreNum);
    OP_CHECK_IF(ret != ge::GRAPH_SUCCESS, OP_LOGE(context, "GetPlatformInfo failed"), return ge::GRAPH_FAILED);

    // 可用 UB 大小
    uint64_t availableUbSize = ubSize - RESERVED_UB_SIZE;

    // ========== 判断访存模式 ==========
    uint32_t memMode = DetermineMemoryMode(shape, normalizedAxes, innerSize);

    // ========== 计算 tile 大小 ==========
    // UB 布局 (根据设计文档):
    // - 输入 buffer: tileSize × sizeof(int8) × 2 (Ping-Pong)
    // - 计算 buffer: tileSize × sizeof(float16) × 2 (需要计算的数据和 reduce 工作区)
    // - 输出 buffer: tileBatchNum × sizeof(int8) × 2 (Ping-Pong)
    //
    // 简化计算: tileSize × (1 + 2×2) = tileSize × 5 bytes (不含输出)
    // 输出 buffer 较小，可以忽略
    
    int64_t bytesPerElement = typeSize * BUFFER_NUM + sizeof(uint16_t) * 2;  // int8×2 + fp16×2
    int64_t tileSize = static_cast<int64_t>(availableUbSize) / bytesPerElement;

    // 对齐到 32B
    int64_t elementsPerBlock = BLOCK_SIZE / typeSize;
    tileSize = (tileSize / elementsPerBlock) * elementsPerBlock;
    OP_CHECK_IF(tileSize <= 0, OP_LOGE(context, "tileSize is 0"), return ge::GRAPH_FAILED);

    // ========== 判断计算模式 ==========
    uint32_t computeMode;
    int64_t tileBatchNum = 1;
    int64_t tileReduceNum = tileSize;
    int64_t numTilesPerReduce = 1;
    int64_t lastTileReduceNum = tileSize;

    if (reduceSize <= tileSize) {
        // Batch 模式：一次 tile 处理多个完整的归约
        computeMode = REDUCE_ALL_COMPUTE_BATCH;
        tileBatchNum = tileSize / reduceSize;
        // 调整 tileSize 为完整的 reduce 向量的倍数
        tileSize = tileBatchNum * reduceSize;
        tileReduceNum = reduceSize;
    } else {
        // LargeSingle 模式：多次 tile 处理一个归约
        computeMode = REDUCE_ALL_COMPUTE_LARGE_SINGLE;
        numTilesPerReduce = (reduceSize + tileSize - 1) / tileSize;
        tileReduceNum = tileSize;
        lastTileReduceNum = reduceSize - (numTilesPerReduce - 1) * tileSize;
        tileBatchNum = 1;
    }

    // ========== 多核划分 ==========
    // 按输出元素数量划分
    int64_t coreNum = (maxCoreNum < outputSize) ? maxCoreNum : outputSize;
    if (coreNum <= 0) coreNum = 1;

    int64_t coreOutputNum = outputSize / coreNum;
    int64_t tailCoreNum = outputSize % coreNum;

    // ========== 计算 tile 数量 ==========
    int64_t tileNum;
    int64_t tailTileSize;
    if (computeMode == REDUCE_ALL_COMPUTE_BATCH) {
        int64_t coreDataNum = coreOutputNum * reduceSize;
        tileNum = (coreDataNum + tileSize - 1) / tileSize;
        tailTileSize = coreDataNum - (tileNum - 1) * tileSize;
        if (tailTileSize <= 0) tailTileSize = tileSize;
    } else {
        // LargeSingle 模式：每个输出需要 numTilesPerReduce 个 tile
        tileNum = coreOutputNum * numTilesPerReduce;
        tailTileSize = lastTileReduceNum;
    }

    // ========== 计算跳步参数 (STRIDED 模式) ==========
    int64_t blockCount = 1;
    int64_t blockLen = tileSize * typeSize;
    int64_t srcStride = 0;
    int64_t dstStride = 0;

    if (memMode == REDUCE_ALL_MEM_STRIDED && !normalizedAxes.empty()) {
        // 跳步访存参数计算
        blockCount = reduceSize;
        blockLen = innerSize * typeSize;
        srcStride = innerSize * typeSize;
        dstStride = 0;
    }

    // ========== 填充 tiling 数据 ==========
    tiling->outerSize = outerSize;
    tiling->reduceSize = reduceSize;
    tiling->innerSize = innerSize;
    tiling->outputSize = outputSize;

    tiling->coreNum = coreNum;
    tiling->coreOutputNum = coreOutputNum;
    tiling->tailCoreNum = tailCoreNum;

    tiling->tileSize = tileSize;
    tiling->tileNum = tileNum;
    tiling->tailTileSize = tailTileSize;

    tiling->memoryMode = memMode;
    tiling->computeMode = computeMode;

    tiling->blockCount = blockCount;
    tiling->blockLen = blockLen;
    tiling->srcStride = srcStride;
    tiling->dstStride = dstStride;

    tiling->tileBatchNum = tileBatchNum;
    tiling->tileReduceNum = tileReduceNum;
    tiling->numTilesPerReduce = numTilesPerReduce;
    tiling->lastTileReduceNum = lastTileReduceNum;

    tiling->alignSize = BLOCK_SIZE;

    // ========== 设置 workspace ==========
    ret = GetWorkspaceSize(context);
    OP_CHECK_IF(ret != ge::GRAPH_SUCCESS, OP_LOGE(context, "GetWorkspaceSize failed"), return ge::GRAPH_FAILED);

    // ========== 设置 tiling key 和 block dim ==========
    uint64_t tilingKey = ComputeTilingKey();
    context->SetTilingKey(tilingKey);
    context->SetBlockDim(coreNum);

    return ge::GRAPH_SUCCESS;
}

// ========== Tiling 注册入口 ==========
IMPL_OP_OPTILING(ReduceAll)
    .Tiling(ReduceAllTilingFunc)
    .TilingParse<ReduceAllCompileInfo>(TilingParseForReduceAll);

} // namespace optiling
