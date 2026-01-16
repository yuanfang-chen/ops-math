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
 * 命名约定（与示例代码保持一致）：
 * - kept_shape/kept_strides: 保留轴的形状和步长
 * - reduced_shape/reduced_strides: 聚合轴的形状和步长
 * - total_output_elements: 输出元素总数
 * - total_reduce_elements: 每次聚合的元素数
 */

#include <set>
#include <cstdio>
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
constexpr uint32_t BLOCK_SIZE = 32U;              // 32B 对齐
constexpr int32_t HALF_BLOCK_LEN = 16;             // BLOCK_SIZE / sizeof(half);
constexpr uint32_t BUFFER_NUM = 2U;               // Ping-Pong buffer
constexpr uint32_t RESERVED_UB_SIZE = 8 * 1024;   // UB 固定预留 8KB
constexpr uint32_t REDUCE_DST_SIZE = 32U;         // 存放聚合结果

struct ReduceAllCompileInfo {};


/**
 * @brief 向上取整除法：计算 ceil(a / b)
 */
inline int64_t DivCeil(int64_t a, int64_t b)
{
    return (a + b - 1) / b;
}

/**
 * @brief 向上对齐：将 value 向上对齐到 align 的倍数
 */
inline int64_t RoundUp(int64_t value, int64_t align)
{
    return (value + align - 1) / align * align;
}

/**
 * @brief 读取 axes 数据
 */
static ge::graphStatus GetReduceAxes(
    gert::TilingContext* context,
    const gert::Shape& inputShape,
    std::vector<int64_t>& normalizedAxes)
{
    constexpr int64_t AXES_INPUT_IDX = 1;

    int64_t rank = static_cast<int64_t>(inputShape.GetDimNum());
    normalizedAxes.clear();
    
    OP_LOGI(context, "[ReduceAll] GetReduceAxes: rank=%ld", rank);

    // 1 取 axes 输入 tensor
    auto axesTensor = context->GetRequiredInputTensor(AXES_INPUT_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, axesTensor);
    
    // 2 计算 axes 元素个数
    auto axesShape = axesTensor->GetShape().GetStorageShape();
    int64_t axesNum = 1;
    for (size_t i = 0; i < axesShape.GetDimNum(); ++i) {
        axesNum *= axesShape.GetDim(i);
    }

    // 3 如果 axes 为空，默认全归约
    if (axesNum == 0) {
        OP_LOGI(context, "[ReduceAll] axes is empty, use full reduce");
        for (int64_t i = 0; i < rank; i++) {
            normalizedAxes.push_back(i);
        }
        return ge::GRAPH_SUCCESS;
    }

    // 4 根据 dtype 读取
    auto axesDesc = context->GetRequiredInputDesc(AXES_INPUT_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, axesDesc);
    ge::DataType axesType = axesDesc->GetDataType();

    normalizedAxes.reserve(static_cast<size_t>(axesNum));

    if (axesType == ge::DT_INT64) {
        const int64_t* p = axesTensor->GetData<int64_t>();
        OP_CHECK_NULL_WITH_CONTEXT(context, p);
        for (int64_t i = 0; i < axesNum; ++i) {
            int64_t axis = p[i];
            OP_LOGI(context, "[ReduceAll] read axis[%ld]=%ld", i, axis);

            if (axis < 0) axis += rank;
            OP_CHECK_IF(axis < 0 || axis >= rank,
                OP_LOGE(context, "[ReduceAll] axis %ld out of range [0, %ld)", axis, rank),
                return ge::GRAPH_FAILED);
            normalizedAxes.push_back(axis);
        }
    } else {
        OP_LOGE(context, "[ReduceAll] axes dtype not supported: %d", static_cast<int>(axesType));
        return ge::GRAPH_FAILED;
    }

    // 5 排序去重
    std::sort(normalizedAxes.begin(), normalizedAxes.end());
    normalizedAxes.erase(std::unique(normalizedAxes.begin(), normalizedAxes.end()), normalizedAxes.end());

    OP_LOGI(context, "[ReduceAll] done, normalizedAxes.size=%zu", normalizedAxes.size());
    return ge::GRAPH_SUCCESS;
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
    // input0: self (布尔张量)
    const gert::StorageShape* inputShape = context->GetInputShape(0);
    OP_CHECK_IF(inputShape == nullptr, OP_LOGE(context, "input shape is nullptr"), return ge::GRAPH_FAILED);
    const gert::Shape& inShape = inputShape->GetStorageShape();
    int64_t ndim = static_cast<int64_t>(inShape.GetDimNum());

    // ========== 读取 axes ==========
    // input1: axes (int32, int64)
    std::vector<int64_t> reduceAxes;
    ge::graphStatus ret = GetReduceAxes(context, inShape, reduceAxes);
    OP_CHECK_IF(ret != ge::GRAPH_SUCCESS, OP_LOGE(context, "GetReduceAxes failed"), return ge::GRAPH_FAILED);


    // 计算原始数据的完整步长 (compute_strides)
    int64_t inStrides[MAX_DIM_NUM] = {0};
    int64_t stride = 1;
    for (int64_t i = ndim - 1; i >= 0; --i) {
        inStrides[i] = stride;
        stride *= inShape.GetDim(i);
    }

    // vector 转 set 方便后面 in 判断
    std::set<int64_t> reduceSet(reduceAxes.begin(), reduceAxes.end());

    // 分离保留轴和聚合轴的 shape 和 strides
    int32_t keptAxisNum = 0;
    int64_t keptShape[MAX_DIM_NUM] = {0};
    int64_t keptStrides[MAX_DIM_NUM] = {0};

    int32_t reducedAxisNum = 0;
    int64_t reducedShape[MAX_DIM_NUM] = {0};
    int64_t reducedStrides[MAX_DIM_NUM] = {0};

    for (int64_t i = 0; i < ndim; ++i) {
        if (reduceSet.count(i)) {
            // 聚合轴
            reducedShape[reducedAxisNum] = inShape.GetDim(i);
            reducedStrides[reducedAxisNum] = inStrides[i];
            reducedAxisNum++;
        } else {
            // 保留轴
            keptShape[keptAxisNum] = inShape.GetDim(i);
            keptStrides[keptAxisNum] = inStrides[i];
            keptAxisNum++;
        }
    }

    // 计算所有输出元素的个数
    int64_t totalOutputElements = 1;
    for (int32_t i = 0; i < keptAxisNum; ++i) {
        totalOutputElements *= keptShape[i];
    }

    // 计算每次聚合的元素的个数
    int64_t reduceElements = 1;
    for (int32_t i = 0; i < reducedAxisNum; ++i) {
        reduceElements *= reducedShape[i];
    }

    // 全归约时输出为标量
    if (keptAxisNum == 0) {
        totalOutputElements = 1;
    }

    // ========== 获取平台信息 ==========
    uint64_t ubSize_u64;
    int64_t maxCoreNum;
    ret = GetPlatformInfo(context, ubSize_u64, maxCoreNum);
    OP_CHECK_IF(ret != ge::GRAPH_SUCCESS, OP_LOGE(context, "GetPlatformInfo failed"), return ge::GRAPH_FAILED);
    int64_t ubSize = static_cast<int64_t>(ubSize_u64);



    // ========== 计算 tileSize ==========
    // UB 布局:
    // - 输入 buffer: tileSize × sizeof(int8) × 2   (Ping-Pong)
    // - 计算 buffer: tileSize × sizeof(float16) + 2 * 32B (reduceDst)  (workBuf)  // x2方便对齐
    // - 输出 buffer: tileBatchNum × sizeof(int8) × 2   (Ping-Pong)
    // - 输入buffer + 输出buffer + 计算buffer <= UB_SIZE
    // 约束：
    // - tileSize > tileBatchNum * reduceElementsAlign
    // - ubSize > 输入buffer + 输出buffer + 计算buffer

    // 计算 tileBatchNum
    int64_t reduceElementsAlign = RoundUp(reduceElements, HALF_BLOCK_LEN);
    int64_t tmpTileBatchNum = (ubSize - 2 * REDUCE_DST_SIZE) / ( 32 * reduceElementsAlign);  //预估一个tileBatchNum
    int64_t outputBufferSize = tmpTileBatchNum * sizeof(int8_t) * 2;    // 计算输出占用
    int64_t tileBatchNum = (ubSize - 2 * REDUCE_DST_SIZE - outputBufferSize) / ( 32 * reduceElementsAlign);
    bool isLargeReduceMode = (tileBatchNum < 2); // 计算模式

    // 计算 tileSize
    int64_t tileSize;    // tile大小
    int64_t tileDataNum; // tile中的实际元素个数
    if (!isLargeReduceMode) {
        // 正常模式：一个 tile 处理 tileBatchNum 个完整的聚合
        tileSize = tileBatchNum * reduceElementsAlign;
        tileDataNum = tileBatchNum * reduceElements;
    } else {
        // 大 reduce 模式：单个聚合太大，一个 tile 只能处理聚合的一部分
        tileBatchNum = 1;
        tileSize = (ubSize - REDUCE_DST_SIZE) / 32;
        tileDataNum = tileSize;
    }

    // 多核任务划分
    int64_t coreNum = std::min(maxCoreNum, totalOutputElements);
    if (coreNum <= 0) coreNum = 1;  // 至少 1 个核心

    int64_t coreOutputNum = totalOutputElements / coreNum;   // 将 totalOutputElements 个输出均匀分配到各核心
    int64_t tailCoreNum   = totalOutputElements % coreNum;   // 前 tailCoreNum 个核心（大核）：每核处理 coreOutputNum + 1 个输出

    // 计算各核心的 Tile 参数
    int64_t tileNum;              // 小核的 tile 数量
    int64_t tailTileSize;         // 小核最后一个 tile 的数据量
    int64_t bigCoreTileNum;       // 大核的 tile 数量
    int64_t bigCoreTailTileSize;  // 大核最后一个 tile 的数据量

    if (!isLargeReduceMode) {
        // ---- 正常模式：一个 tile 可处理多个完整聚合 ----
        // 小核参数
        int64_t smallCoreDataNum = coreOutputNum * reduceElements;
        tileNum = DivCeil(smallCoreDataNum, tileDataNum);  // 使用 tileDataNum
        
        // tailTileSize 需要转换为对齐后的大小
        int64_t remainingData = smallCoreDataNum - (tileNum - 1) * tileDataNum;
        int64_t remainingBatch = DivCeil(remainingData, reduceElements);
        tailTileSize = remainingBatch * reduceElementsAlign;  // 对齐后的大小
        
        // 大核参数类似处理
        int64_t bigCoreDataNum = (coreOutputNum + 1) * reduceElements;
        bigCoreTileNum = DivCeil(bigCoreDataNum, tileDataNum);
        int64_t bigRemainingData = bigCoreDataNum - (bigCoreTileNum - 1) * tileDataNum;
        int64_t bigRemainingBatch = DivCeil(bigRemainingData, reduceElements);
        bigCoreTailTileSize = bigRemainingBatch * reduceElementsAlign;

    } else {
        // ---- 大 reduce 模式：单个输出需要多个 tile ----
        
        // 每个输出需要的 tile 数
        int64_t tilesPerOutput = DivCeil(reduceElements, tileSize);
        
        // 最后一个 tile 的大小
        int64_t lastTileSizePerOutput = reduceElements - (tilesPerOutput - 1) * tileSize;
        if (lastTileSizePerOutput <= 0) lastTileSizePerOutput = tileSize;

        // 小核参数
        tileNum = coreOutputNum * tilesPerOutput;
        tailTileSize = lastTileSizePerOutput;

        // 大核参数
        bigCoreTileNum      = (coreOutputNum + 1) * tilesPerOutput;
        bigCoreTailTileSize = lastTileSizePerOutput;
    }

    // ========== 填充 tiling 数据 ==========
    tiling->totalOutputElements = totalOutputElements;
    tiling->reduceElements = reduceElements;

    tiling->coreOutputNum = coreOutputNum;
    tiling->tailCoreNum = tailCoreNum;

    tiling->tileSize = tileSize;
    tiling->tileBatchNum = tileBatchNum;
    tiling->tileNum = tileNum;
    tiling->tailTileSize = tailTileSize;
    tiling->bigCoreTileNum = bigCoreTileNum;
    tiling->bigCoreTailTileSize = bigCoreTailTileSize;

    tiling->keptAxisNum = keptAxisNum;
    tiling->reducedAxisNum = reducedAxisNum;
    for (int32_t i = 0; i < MAX_DIM_NUM; i++) {
        tiling->keptShape[i] = keptShape[i];
        tiling->keptStrides[i] = keptStrides[i];
        tiling->reducedShape[i] = reducedShape[i];
        tiling->reducedStrides[i] = reducedStrides[i];
    }

    // ========== 打印关键 tiling 参数 ==========
    printf("[ReduceAll] ====== Tiling Parameters ======\n");
    printf("[ReduceAll] ubSize=%ld, reduceElementsAlign=%ld\n", ubSize, reduceElementsAlign);

    printf("[ReduceAll] totalOutputElements=%ld, reduceElements=%ld\n", 
            totalOutputElements, reduceElements);
    printf("[ReduceAll] coreNum=%ld, coreOutputNum=%ld, tailCoreNum=%ld\n", 
            coreNum, coreOutputNum, tailCoreNum);
    printf("[ReduceAll] tileSize=%ld, tileBatchNum=%ld\n", tileSize, tileBatchNum);
    printf("[ReduceAll] 小核: tileNum=%ld, tailTileSize=%ld\n", tileNum, tailTileSize);
    printf("[ReduceAll] 大核: bigCoreTileNum=%ld, bigCoreTailTileSize=%ld\n", bigCoreTileNum, bigCoreTailTileSize);
    printf("[ReduceAll] keptAxisNum=%d, reducedAxisNum=%d\n", keptAxisNum, reducedAxisNum);
    for (int32_t i = 0; i < keptAxisNum; i++) {
        printf("[ReduceAll] keptShape[%d]=%ld, keptStrides[%d]=%ld\n", 
                i, keptShape[i], i, keptStrides[i]);
    }
    for (int32_t i = 0; i < reducedAxisNum; i++) {
        printf("[ReduceAll] reducedShape[%d]=%ld, reducedStrides[%d]=%ld\n", 
                i, reducedShape[i], i, reducedStrides[i]);
    }
    printf("[ReduceAll] ================================\n");

    // ========== 设置 workspace ==========
    ret = GetWorkspaceSize(context);
    OP_CHECK_IF(ret != ge::GRAPH_SUCCESS, OP_LOGE(context, "GetWorkspaceSize failed"), return ge::GRAPH_FAILED);

    // ========== 设置 tiling key 和 block dim ==========
    uint64_t tilingKey = ComputeTilingKey();
    context->SetTilingKey(tilingKey);
    context->SetBlockDim(coreNum);

    OP_LOGI(context, "[ReduceAll] Tiling completed successfully!");
    return ge::GRAPH_SUCCESS;
}

// ========== Tiling 注册入口 ==========
IMPL_OP_OPTILING(ReduceAll)
    .Tiling(ReduceAllTilingFunc)
    .TilingParse<ReduceAllCompileInfo>(TilingParseForReduceAll);

} // namespace optiling
