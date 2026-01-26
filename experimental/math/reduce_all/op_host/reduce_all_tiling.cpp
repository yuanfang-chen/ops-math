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
 * 实现基于基本块的切分策略：
 * 1. 轴融合：合并连续的 R 轴和 K 轴
 * 2. 确定基本块：从右向左扫描找到切分轴
 * 3. 按基本块均匀分核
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
const uint32_t UB_BUFFER_FACTOR = 48;  // 根据设计文档: (8+8)*2 + 16 = 48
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
 * 例如:
 * shape=[2,3,4,5,6] axes=[1,2,3,4] -> fusedShape=[2, 360] fusedAxes=[0, 1]（第1轴是R）
 * shape=[2,3,4,5,6] axes=[1,2,4]   -> fusedShape=[2, 12, 5, 6] fusedAxes=[0, 1, 0, 1]
 */
static void FuseAxes(const gert::Shape& inputShape,
                     const std::vector<int64_t>& normalizedAxes,
                     std::vector<uint32_t>& fusedDims,
                     std::vector<uint32_t>& fusedIsReduce)
{
    size_t ndim = inputShape.GetDimNum();
    if (ndim == 0) {
        fusedDims.clear();
        fusedIsReduce.clear();
        return;
    }

    // 标记每个轴是 R 还是 K
    std::vector<bool> isReduceAxis(ndim, false);
    for (int64_t axis : normalizedAxes) {
        isReduceAxis[static_cast<size_t>(axis)] = true;
    }

    fusedDims.clear();
    fusedIsReduce.clear();

    // 从最内层(右侧)向外扫描，合并连续同类型轴
    bool currentIsReduce = isReduceAxis[ndim - 1];
    uint64_t currentSize = static_cast<uint64_t>(inputShape.GetDim(ndim - 1));

    for (int64_t i = static_cast<int64_t>(ndim) - 2; i >= 0; --i) {
        size_t idx = static_cast<size_t>(i);
        if (isReduceAxis[idx] == currentIsReduce) {
            currentSize *= static_cast<uint64_t>(inputShape.GetDim(idx));
        } else {
            // 类型变化，保存当前段
            fusedDims.insert(fusedDims.begin(), static_cast<uint32_t>(currentSize));
            fusedIsReduce.insert(fusedIsReduce.begin(), currentIsReduce ? 1 : 0);

            currentIsReduce = isReduceAxis[idx];
            currentSize = static_cast<uint64_t>(inputShape.GetDim(idx));
        }
    }

    // 保存最后一段
    fusedDims.insert(fusedDims.begin(), static_cast<uint32_t>(currentSize));
    fusedIsReduce.insert(fusedIsReduce.begin(), currentIsReduce ? 1 : 0);
}

/**
 * @brief 计算 TileSize 上限
 *
 * 根据设计文档：
 * UB 分配：输入 R*K 个 int8，输出 K 个 int8（双缓冲）
 * innerR 模式需要 R*K 个 fp16 的 workBuffer
 * (tileSize * 8 + tileSize * 8) * 2 + tileSize * 16 <= ubSize
 * tileSize = ubSize / 48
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
 * @brief 确定基本块：从右向左扫描，找到第一个累积大小超过 TileSize 的轴
 *
 * 切分轴右侧的所有维度构成基本块
 */
static void DetermineBasicBlock(const std::vector<uint32_t>& fusedDims,
                                const std::vector<uint32_t>& fusedIsReduce,
                                uint32_t maxTileSize,
                                uint32_t& splitAxisIndex,
                                uint32_t& basicBlockSize,
                                uint32_t& innerK,
                                uint32_t& innerR)
{
    size_t dimCount = fusedDims.size();

    if (dimCount == 0) {
        splitAxisIndex = 0;
        basicBlockSize = 1;
        innerK = 1;
        innerR = 1;
        return;
    }

    uint64_t accumSize = 1;
    splitAxisIndex = static_cast<uint32_t>(dimCount);  // 默认不切分

    // 从右(index 0)向左扫描
    for (size_t i = 0; i < dimCount; ++i) {
        uint64_t newSize = accumSize * fusedDims[i];

        if (newSize > maxTileSize) {
            splitAxisIndex = static_cast<uint32_t>(i);
            break;
        }
        accumSize = newSize;
    }

    // 计算基本块大小和 innerK/innerR
    basicBlockSize = 1;
    innerK = 1;
    innerR = 1;

    for (size_t i = 0; i < splitAxisIndex && i < dimCount; ++i) {
        basicBlockSize *= fusedDims[i];
        if (fusedIsReduce[i]) {
            innerR *= fusedDims[i];
        } else {
            innerK *= fusedDims[i];
        }
    }

    // 如果 splitAxisIndex == dimCount，说明整个张量都能装入一个 tile
    if (splitAxisIndex >= dimCount) {
        splitAxisIndex = static_cast<uint32_t>(dimCount - 1);
        basicBlockSize = static_cast<uint32_t>(accumSize);
    }
}

/**
 * @brief 计算输出地址辅助信息
 *
 * 用于从 blockGlobalIdx 计算 output 的 GM 偏移
 */
static void ComputeOutputAddressInfo(const std::vector<uint32_t>& fusedDims,
                                     const std::vector<uint32_t>& fusedIsReduce,
                                     uint32_t splitAxisIndex,
                                     ReduceAllTilingData* tiling)
{
    size_t dimCount = fusedDims.size();

    // 计算基本块外的 K 轴信息
    tiling->numOuterKAxes = 0;

    uint64_t divisor = 1;
    uint64_t outputStride = 1;

    // 从切分轴开始向左（高维）遍历
    for (size_t i = splitAxisIndex; i < dimCount; ++i) {
        if (!fusedIsReduce[i]) {
            // 这是一个 K 轴
            uint32_t idx = tiling->numOuterKAxes;
            tiling->outerKDivisors[idx] = static_cast<uint32_t>(divisor);
            tiling->outerKModulos[idx] = fusedDims[i];
            tiling->outerKStrides[idx] = static_cast<uint32_t>(outputStride);

            outputStride *= fusedDims[i];
            tiling->numOuterKAxes++;
        }
        divisor *= fusedDims[i];
    }
}

/**
 * @brief 按基本块均匀分核
 */
static void ComputeCoreAllocation(ReduceAllTilingData* tiling, uint32_t availableCores)
{
    uint32_t totalBlocks = tiling->totalBasicBlocks;

    if (totalBlocks == 0) {
        tiling->coreNum = 1;
        tiling->blocksPerCore = 0;
        tiling->largeCoreCount = 0;
        return;
    }

    // 使用的核心数不超过基本块数
    tiling->coreNum = (totalBlocks < availableCores) ? totalBlocks : availableCores;

    // 均匀分配
    tiling->blocksPerCore = totalBlocks / tiling->coreNum;
    tiling->largeCoreCount = totalBlocks % tiling->coreNum;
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

        // 获取 workspace 大小
        size_t usrSize = 0;
        uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
        size_t* currentWorkspace = context->GetWorkspaceSizes(1);
        currentWorkspace[0] = usrSize + sysWorkspaceSize;

        return ge::GRAPH_SUCCESS;
    }

    // 轴融合
    std::vector<uint32_t> fusedDims;
    std::vector<uint32_t> fusedIsReduce;
    FuseAxes(inputShape, normalizedAxes, fusedDims, fusedIsReduce);

    // 保存融合结果
    tiling->fusedDimCount = static_cast<uint32_t>(fusedDims.size());
    for (size_t i = 0; i < fusedDims.size() && i < REDUCE_ALL_MAX_FUSED_DIMS; ++i) {
        tiling->fusedDims[i] = fusedDims[i];
        tiling->fusedAxes[i] = fusedIsReduce[i];
    }

    // 计算输出大小
    uint64_t totalOutputSize = 1;
    for (size_t i = 0; i < fusedDims.size(); ++i) {
        if (!fusedIsReduce[i]) {
            totalOutputSize *= fusedDims[i];
        }
    }
    tiling->totalOutputSize = totalOutputSize;

    // 计算最大 TileSize
    uint32_t maxTileSize = ComputeMaxTileSize(ubSize);

    // 确定基本块
    uint32_t splitAxisIndex, basicBlockSize, innerK, innerR;
    DetermineBasicBlock(fusedDims, fusedIsReduce, maxTileSize,
                        splitAxisIndex, basicBlockSize, innerK, innerR);

    tiling->splitAxisIndex = splitAxisIndex;
    tiling->basicBlockSize = basicBlockSize;
    tiling->innerK = innerK;
    tiling->innerR = innerR;
    tiling->splitAxisIsReduce = (splitAxisIndex < fusedDims.size()) ? fusedIsReduce[splitAxisIndex] : 0;

    // 计算总基本块数
    uint64_t totalBlocks = 1;
    for (size_t i = splitAxisIndex; i < fusedDims.size(); ++i) {
        totalBlocks *= fusedDims[i];
    }
    tiling->totalBasicBlocks = static_cast<uint32_t>(totalBlocks);

    // 计算每个 Tile 能装多少基本块
    tiling->blocksPerTile = maxTileSize / basicBlockSize;
    if (tiling->blocksPerTile == 0) {
        tiling->blocksPerTile = 1;
    }

    tiling->tileSize = tiling->blocksPerTile * basicBlockSize;
    tiling->tileSizeAligned = AlignUp(tiling->tileSize, BLOCK_SIZE);

    // 计算 Tile 内的 K/R 结构
    tiling->tileInnerK = innerK * ((tiling->splitAxisIsReduce == 0 && splitAxisIndex < fusedDims.size()) ?
                                   tiling->blocksPerTile : 1);
    tiling->tileInnerR = innerR * ((tiling->splitAxisIsReduce == 1 && splitAxisIndex < fusedDims.size()) ?
                                   tiling->blocksPerTile : 1);

    // 计算输出地址辅助信息
    ComputeOutputAddressInfo(fusedDims, fusedIsReduce, splitAxisIndex, tiling);

    // 核间分配
    ComputeCoreAllocation(tiling, availableCores);

    // 对齐信息
    tiling->innerKAligned = AlignUp(tiling->innerK, BLOCK_SIZE);
    tiling->outputSizeAligned = AlignUp(static_cast<uint32_t>(tiling->totalOutputSize), BLOCK_SIZE);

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