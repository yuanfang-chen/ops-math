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
 * \brief ReduceAll tiling function implementation
 *
 * 简化设计：
 * 1. 轴融合：合并连续的 R 轴和 K 轴
 * 2. 按元素均匀切分到各核心
 * 3. 复杂计算逻辑在 Kernel 中处理
 */

#include <algorithm>
#include <cmath>
#include <vector>

#include "log/log.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling_base/tiling_util.h"
#include "../op_kernel/reduce_all_tiling_data.h"
#include "../op_kernel/reduce_all_tiling_key.h"

namespace optiling {

const uint32_t BLOCK_SIZE = 32;
const uint32_t UB_BUFFER_FACTOR = 48;  // (tileSize*8 + tileSize*8)*2 + tileSize*16 = 48*tileSize
const uint32_t MIN_TILE_SIZE = 256;

struct ReduceAllCompileInfo {};

static inline uint32_t AlignUp(uint32_t value, uint32_t alignment)
{
    return ((value + alignment - 1) / alignment) * alignment;
}

static inline uint32_t AlignDown(uint32_t value, uint32_t alignment)
{
    return (value / alignment) * alignment;
}

/**
 * @brief 解析并验证输入参数
 */
static bool ParseAndValidate(const gert::Shape& inputShape,
                             const int64_t* axesData,
                             size_t axesCount,
                             uint64_t& totalInputSize,
                             std::vector<int64_t>& normalizedAxes,
                             bool& hasZeroDim,
                             bool& isFullReduce)
{
    int64_t ndim = static_cast<int64_t>(inputShape.GetDimNum());

    totalInputSize = 1;
    hasZeroDim = false;
    for (size_t i = 0; i < inputShape.GetDimNum(); ++i) {
        int64_t dimVal = inputShape.GetDim(i);
        if (dimVal == 0) {
            hasZeroDim = true;
        }
        totalInputSize *= static_cast<uint64_t>(dimVal);
    }

    // 空 axes 表示全规约
    if (axesCount == 0) {
        isFullReduce = true;
        normalizedAxes.clear();
        for (int64_t i = 0; i < ndim; ++i) {
            normalizedAxes.push_back(i);
        }
        return true;
    }

    normalizedAxes.clear();
    normalizedAxes.reserve(axesCount);

    for (size_t i = 0; i < axesCount; ++i) {
        int64_t axis = axesData[i];

        // 处理负数索引
        if (axis < 0) {
            axis += ndim;
        }

        if (axis < 0 || axis >= ndim) {
            return false;
        }

        // 检查重复
        if (std::find(normalizedAxes.begin(), normalizedAxes.end(), axis) != normalizedAxes.end()) {
            return false;
        }

        normalizedAxes.push_back(axis);
    }

    std::sort(normalizedAxes.begin(), normalizedAxes.end());
    isFullReduce = (normalizedAxes.size() == static_cast<size_t>(ndim));

    return true;
}

/**
 * @brief 轴融合：将连续的 R 轴和 K 轴合并
 *
 * 从最内层向外扫描，合并连续同类型的轴
 * 结果按照从外到内的顺序存储（index 0 是最外层）
 */
static void FuseAxes(const gert::Shape& inputShape,
                     const std::vector<int64_t>& normalizedAxes,
                     std::vector<uint32_t>& fusedDims,
                     std::vector<uint32_t>& fusedStrides,
                     std::vector<uint32_t>& fusedIsReduce)
{
    size_t ndim = inputShape.GetDimNum();
    if (ndim == 0) {
        fusedDims.clear();
        fusedStrides.clear();
        fusedIsReduce.clear();
        return;
    }

    // 标记每个轴是 R 还是 K
    std::vector<bool> isReduceAxis(ndim, false);
    for (int64_t axis : normalizedAxes) {
        isReduceAxis[static_cast<size_t>(axis)] = true;
    }

    // 计算原始 shape 的 strides（从右到左累乘）
    std::vector<uint64_t> originalStrides(ndim);
    uint64_t stride = 1;
    for (int64_t i = static_cast<int64_t>(ndim) - 1; i >= 0; --i) {
        originalStrides[static_cast<size_t>(i)] = stride;
        stride *= static_cast<uint64_t>(inputShape.GetDim(i));
    }

    fusedDims.clear();
    fusedStrides.clear();
    fusedIsReduce.clear();

    // 从最内层(右侧)向外扫描，合并连续同类型轴
    bool currentIsReduce = isReduceAxis[ndim - 1];
    uint64_t currentSize = static_cast<uint64_t>(inputShape.GetDim(ndim - 1));
    uint64_t currentStride = originalStrides[ndim - 1];  // 最内层的 stride

    for (int64_t i = static_cast<int64_t>(ndim) - 2; i >= 0; --i) {
        size_t idx = static_cast<size_t>(i);
        if (isReduceAxis[idx] == currentIsReduce) {
            // 同类型，合并
            currentSize *= static_cast<uint64_t>(inputShape.GetDim(idx));
            // stride 取最内层的（已经是 currentStride）
        } else {
            // 类型变化，保存当前段
            fusedDims.insert(fusedDims.begin(), static_cast<uint32_t>(currentSize));
            fusedStrides.insert(fusedStrides.begin(), static_cast<uint32_t>(currentStride));
            fusedIsReduce.insert(fusedIsReduce.begin(), currentIsReduce ? 1 : 0);

            currentIsReduce = isReduceAxis[idx];
            currentSize = static_cast<uint64_t>(inputShape.GetDim(idx));
            currentStride = originalStrides[idx];
        }
    }

    // 保存最后一段（最外层）
    fusedDims.insert(fusedDims.begin(), static_cast<uint32_t>(currentSize));
    fusedStrides.insert(fusedStrides.begin(), static_cast<uint32_t>(currentStride));
    fusedIsReduce.insert(fusedIsReduce.begin(), currentIsReduce ? 1 : 0);
}

/**
 * @brief 计算输出 shape 信息
 */
static void ComputeOutputShape(const std::vector<uint32_t>& fusedDims,
                               const std::vector<uint32_t>& fusedIsReduce,
                               std::vector<uint32_t>& outputDims,
                               std::vector<uint32_t>& outputStrides,
                               uint64_t& totalOutputSize)
{
    outputDims.clear();
    outputStrides.clear();
    totalOutputSize = 1;

    // 收集所有 K 轴
    for (size_t i = 0; i < fusedDims.size(); ++i) {
        if (fusedIsReduce[i] == 0) {
            outputDims.push_back(fusedDims[i]);
            totalOutputSize *= fusedDims[i];
        }
    }

    // 计算输出的 strides（从右到左累乘）
    if (!outputDims.empty()) {
        outputStrides.resize(outputDims.size());
        uint32_t stride = 1;
        for (int64_t i = static_cast<int64_t>(outputDims.size()) - 1; i >= 0; --i) {
            outputStrides[static_cast<size_t>(i)] = stride;
            stride *= outputDims[static_cast<size_t>(i)];
        }
    }

    if (totalOutputSize == 0) {
        totalOutputSize = 1;  // 全规约情况
    }
}

/**
 * @brief 确定规约模式
 */
static uint32_t DetermineReduceMode(const std::vector<uint32_t>& fusedIsReduce,
                                    bool isAllReduce,
                                    bool isNoReduce)
{
    if (isAllReduce) {
        return MODE_ALL_REDUCE;
    }
    if (isNoReduce) {
        return MODE_NO_REDUCE;
    }

    size_t dimCount = fusedIsReduce.size();
    if (dimCount == 0) {
        return MODE_ALL_REDUCE;
    }

    // 检查是否是简单的 KR 或 RK 模式
    if (dimCount == 2) {
        // fusedIsReduce[0] 是最外层，fusedIsReduce[1] 是最内层
        if (fusedIsReduce[1] == 0 && fusedIsReduce[0] == 1) {
            // 最内层是 K，外层是 R -> KR 模式
            return MODE_KR;
        } else if (fusedIsReduce[1] == 1 && fusedIsReduce[0] == 0) {
            // 最内层是 R，外层是 K -> RK 模式
            return MODE_RK;
        }
    }

    // 其他复杂模式
    return MODE_GENERAL;
}

/**
 * @brief 计算 TileSize 上限
 */
static uint32_t ComputeMaxTileSize(uint64_t ubSize)
{
    uint32_t maxTileSize = static_cast<uint32_t>(ubSize / UB_BUFFER_FACTOR);
    maxTileSize = AlignDown(maxTileSize, BLOCK_SIZE);

    if (maxTileSize < MIN_TILE_SIZE) {
        maxTileSize = MIN_TILE_SIZE;
    }

    return maxTileSize;
}

/**
 * @brief 按元素均匀分核
 */
static void ComputeCoreAllocation(uint64_t totalElements,
                                  uint32_t tileSize,
                                  uint32_t availableCores,
                                  uint32_t& coreNum,
                                  uint64_t& elementsPerCore,
                                  uint32_t& largeCoreCount)
{
    if (totalElements == 0) {
        coreNum = 1;
        elementsPerCore = 0;
        largeCoreCount = 0;
        return;
    }

    // 如果总元素数 <= tileSize * coreNum，需要减少核心数
    // 尽可能让每个核心至少处理一个完整的 tile
    uint64_t maxCores = (totalElements + tileSize - 1) / tileSize;
    if (maxCores < availableCores) {
        coreNum = static_cast<uint32_t>(maxCores);
    } else {
        coreNum = availableCores;
    }

    if (coreNum == 0) {
        coreNum = 1;
    }

    // 均匀分配
    elementsPerCore = totalElements / coreNum;
    largeCoreCount = static_cast<uint32_t>(totalElements % coreNum);
}

/**
 * @brief 主 Tiling 函数
 */
static ge::graphStatus ReduceAllTilingFunc(gert::TilingContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);

    const gert::StorageShape* selfShape = context->GetInputShape(0);
    OP_CHECK_IF(selfShape == nullptr, OP_LOGE(context, "selfShape is nullptr"), return ge::GRAPH_FAILED);
    const gert::Shape& inputShape = selfShape->GetStorageShape();

    const gert::Tensor* axesTensor = context->GetInputTensor(1);
    OP_CHECK_IF(axesTensor == nullptr, OP_LOGE(context, "axesTensor is nullptr"), return ge::GRAPH_FAILED);
    const int64_t* axesData = axesTensor->GetData<int64_t>();
    size_t axesCount = static_cast<size_t>(axesTensor->GetShapeSize());

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    uint32_t availableCores = ascendcPlatform.GetCoreNum();

    ReduceAllTilingData* tiling = context->GetTilingData<ReduceAllTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(
        memset_s(tiling, sizeof(ReduceAllTilingData), 0, sizeof(ReduceAllTilingData)) != EOK,
        OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);

    // 解析输入参数
    uint64_t totalInputSize = 0;
    std::vector<int64_t> normalizedAxes;
    bool hasZeroDim = false;
    bool isFullReduce = false;

    if (!ParseAndValidate(inputShape, axesData, axesCount, totalInputSize,
                          normalizedAxes, hasZeroDim, isFullReduce)) {
        OP_LOGE(context, "ParseAndValidate failed");
        return ge::GRAPH_FAILED;
    }

    tiling->totalInputSize = totalInputSize;
    tiling->isAllReduce = isFullReduce ? 1 : 0;

    // 处理空输入
    if (hasZeroDim || totalInputSize == 0) {
        tiling->isEmptyInput = 1;
        tiling->totalOutputSize = isFullReduce ? 1 : 0;

        if (!isFullReduce) {
            uint64_t outputSize = 1;
            for (size_t i = 0; i < inputShape.GetDimNum(); ++i) {
                bool isReduceAxis = std::find(normalizedAxes.begin(), normalizedAxes.end(),
                                              static_cast<int64_t>(i)) != normalizedAxes.end();
                if (!isReduceAxis) {
                    outputSize *= static_cast<uint64_t>(inputShape.GetDim(i));
                }
            }
            tiling->totalOutputSize = (outputSize > 0) ? outputSize : 1;
        }

        tiling->outputSizeAligned = AlignUp(static_cast<uint32_t>(tiling->totalOutputSize), BLOCK_SIZE);
        tiling->coreNum = 1;

        context->SetBlockDim(tiling->coreNum);
        uint32_t tilingKey = GET_TPL_TILING_KEY(REDUCE_ALL_KEY_INT8);
        context->SetTilingKey(tilingKey);

        size_t usrSize = 0;
        uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
        size_t* currentWorkspace = context->GetWorkspaceSizes(1);
        currentWorkspace[0] = usrSize + sysWorkspaceSize;

        return ge::GRAPH_SUCCESS;
    }

    // 轴融合
    std::vector<uint32_t> fusedDims;
    std::vector<uint32_t> fusedStrides;
    std::vector<uint32_t> fusedIsReduce;
    FuseAxes(inputShape, normalizedAxes, fusedDims, fusedStrides, fusedIsReduce);

    // 保存融合结果
    tiling->fusedDimCount = static_cast<uint32_t>(fusedDims.size());
    for (size_t i = 0; i < fusedDims.size() && i < REDUCE_ALL_MAX_FUSED_DIMS; ++i) {
        tiling->fusedDims[i] = fusedDims[i];
        tiling->fusedStrides[i] = fusedStrides[i];
        tiling->fusedAxes[i] = fusedIsReduce[i];
    }

    // 计算输出 shape
    std::vector<uint32_t> outputDims;
    std::vector<uint32_t> outputStrides;
    uint64_t totalOutputSize = 0;
    ComputeOutputShape(fusedDims, fusedIsReduce, outputDims, outputStrides, totalOutputSize);

    tiling->totalOutputSize = totalOutputSize;
    tiling->outputDimCount = static_cast<uint32_t>(outputDims.size());
    for (size_t i = 0; i < outputDims.size() && i < REDUCE_ALL_MAX_FUSED_DIMS; ++i) {
        tiling->outputDims[i] = outputDims[i];
        tiling->outputStrides[i] = outputStrides[i];
    }

    // 判断是否无规约（所有轴都是 K）
    bool isNoReduce = normalizedAxes.empty();
    tiling->isNoReduce = isNoReduce ? 1 : 0;

    // 确定规约模式
    tiling->reduceMode = DetermineReduceMode(fusedIsReduce, isFullReduce, isNoReduce);

    // 计算 TileSize
    uint32_t tileSize = ComputeMaxTileSize(ubSize);
    tiling->tileSize = tileSize;
    tiling->tileSizeAligned = AlignUp(tileSize, BLOCK_SIZE);

    // 核间分配
    ComputeCoreAllocation(totalInputSize, tileSize, availableCores,
                          tiling->coreNum, tiling->elementsPerCore, tiling->largeCoreCount);

    // 对齐信息
    tiling->outputSizeAligned = AlignUp(static_cast<uint32_t>(totalOutputSize), BLOCK_SIZE);

    context->SetBlockDim(tiling->coreNum);

    uint32_t tilingKey = GET_TPL_TILING_KEY(REDUCE_ALL_KEY_INT8);
    context->SetTilingKey(tilingKey);

    // 获取 workspace 大小
    size_t usrSize = 0;
    uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = usrSize + sysWorkspaceSize;

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForReduceAll([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(ReduceAll).Tiling(ReduceAllTilingFunc).TilingParse<ReduceAllCompileInfo>(TilingParseForReduceAll);

}  // namespace optiling