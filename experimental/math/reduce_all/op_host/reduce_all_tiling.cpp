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
constexpr uint32_t BLOCK_SIZE = 32U;            // 32B 对齐
constexpr uint32_t BUFFER_NUM = 2U;             // Ping-Pong buffer
constexpr uint32_t RESERVED_UB_SIZE = 8 * 1024; // UB 固定预留 8KB

struct ReduceAllCompileInfo {};


/**
 * @brief 从属性读取 axes 数据
 * 
 * axes 作为属性传入，可以在 host 侧直接读取
 */
static ge::graphStatus ReadAxesFromAttr(
    gert::TilingContext* context,
    const gert::Shape& inputShape,
    std::vector<int64_t>& normalizedAxes)
{
    int64_t rank = static_cast<int64_t>(inputShape.GetDimNum());
    normalizedAxes.clear();
    
    OP_LOGI(context, "[ReduceAll] ReadAxesFromAttr: rank=%ld", rank);

    // 从属性获取 axes (使用 ContinuousVector 获取 ListInt 类型)
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    
    auto axesVec = attrs->GetAttrPointer<gert::ContinuousVector>(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, axesVec);
    
    size_t axesNum = axesVec->GetSize();
    OP_LOGI(context, "[ReduceAll] axesNum=%zu", axesNum);

    // 如果 axes 为空，默认全归约
    if (axesNum == 0) {
        OP_LOGI(context, "[ReduceAll] axes is empty, use full reduce");
        for (int64_t i = 0; i < rank; i++) {
            normalizedAxes.push_back(i);
        }
        return ge::GRAPH_SUCCESS;
    }

    // 获取 axes 数据指针
    const int64_t* axesData = static_cast<const int64_t*>(axesVec->GetData());
    normalizedAxes.reserve(axesNum);

    // 读取 axes 值
    for (size_t i = 0; i < axesNum; i++) {
        int64_t axis = axesData[i];
        OP_LOGI(context, "[ReduceAll] read axis[%zu]=%ld", i, axis);

        // 处理负索引
        if (axis < 0) {
            axis += rank;
        }
        OP_CHECK_IF(axis < 0 || axis >= rank,
            OP_LOGE(context, "axis %ld out of range [0, %ld)", axis, rank),
            return ge::GRAPH_FAILED);
        normalizedAxes.push_back(axis);
    }

    // 排序并去重
    std::sort(normalizedAxes.begin(), normalizedAxes.end());
    normalizedAxes.erase(std::unique(normalizedAxes.begin(), normalizedAxes.end()),
                         normalizedAxes.end());

    OP_LOGI(context, "[ReduceAll] ReadAxesFromAttr done, normalizedAxes.size=%zu", normalizedAxes.size());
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

    constexpr uint32_t typeSize = sizeof(int8_t);

    // ========== 从属性读取 axes ==========
    std::vector<int64_t> reduceAxes;
    ge::graphStatus ret = ReadAxesFromAttr(context, inShape, reduceAxes);
    OP_CHECK_IF(ret != ge::GRAPH_SUCCESS, OP_LOGE(context, "ReadAxesFromAttr failed"), return ge::GRAPH_FAILED);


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
    uint64_t ubSize;
    int64_t maxCoreNum;
    ret = GetPlatformInfo(context, ubSize, maxCoreNum);
    OP_CHECK_IF(ret != ge::GRAPH_SUCCESS, OP_LOGE(context, "GetPlatformInfo failed"), return ge::GRAPH_FAILED);

    uint64_t availableUbSize = ubSize - RESERVED_UB_SIZE;

    // ========== 计算 tile 容量 ==========
    // UB 布局:
    // - 输入 buffer: tileSize × sizeof(int8) × 2 (Ping-Pong)
    // - 计算 buffer: tileSize × sizeof(float16) × 2 (xFp16 + workBuf) + 32B (reduceDst)
    // - 输出 buffer: tileBatchNum × sizeof(int8) × 2 (Ping-Pong)
    constexpr int64_t REDUCE_DST_SIZE = 32;  // reduceDst 固定 32B
    int64_t bytesPerElement = typeSize * BUFFER_NUM + sizeof(uint16_t) * 2;  // int8×2 + fp16×2
    int64_t fixedOverhead = REDUCE_DST_SIZE;  // reduceDst 固定开销
    int64_t tileCapacity = static_cast<int64_t>(availableUbSize - fixedOverhead) / bytesPerElement;

    // 对齐到 32B
    int64_t elementsPerBlock = BLOCK_SIZE / typeSize;
    tileCapacity = (tileCapacity / elementsPerBlock) * elementsPerBlock;
    OP_CHECK_IF(tileCapacity <= 0, OP_LOGE(context, "tileCapacity is 0"), return ge::GRAPH_FAILED);

    // ========== 计算 tileBatchNum 和 tileSize ==========
    int64_t tileBatchNum;
    int64_t tileSize;

    if (reduceElements <= tileCapacity) {
        // 正常情况：一次 tile 可以处理多个完整聚合
        tileBatchNum = tileCapacity / reduceElements;
        tileSize = tileBatchNum * reduceElements;
    } else {
        // 大 reduce 情况：每个 tile 只能处理一个聚合的一部分
        tileBatchNum = 1;
        tileSize = tileCapacity;
    }

    // ========== 多核划分 ==========
    int64_t coreNum = (maxCoreNum < totalOutputElements) ? maxCoreNum : totalOutputElements;
    // int64_t coreNum = 1;
    if (coreNum <= 0) coreNum = 1;

    int64_t coreOutputNum = totalOutputElements / coreNum;    //  小核的输出数量
    int64_t tailCoreNum = totalOutputElements % coreNum;      //  大核多处理一个输出

    // ========== 计算大核和小核的 tile 参数 ==========
    // 小核: coreOutputNum 个输出元素
    // 大核: coreOutputNum + 1 个输出元素
    int64_t tileNum;           // 小核的 tile 数量
    int64_t tailTileSize;      // 小核最后一个 tile 的大小
    int64_t bigCoreTileNum;    // 大核的 tile 数量
    int64_t bigCoreTailTileSize; // 大核最后一个 tile 的大小

    if (reduceElements <= tileCapacity) {
        // 正常情况：一个 tile 可以处理多个完整聚合
        // 小核
        int64_t coreDataNum = coreOutputNum * reduceElements;
        tileNum = (coreDataNum + tileSize - 1) / tileSize;
        tailTileSize = coreDataNum - (tileNum - 1) * tileSize;
        if (tailTileSize <= 0) tailTileSize = tileSize;

        // 大核（多处理一个输出元素）
        int64_t bigCoreDataNum = (coreOutputNum + 1) * reduceElements;
        bigCoreTileNum = (bigCoreDataNum + tileSize - 1) / tileSize;
        bigCoreTailTileSize = bigCoreDataNum - (bigCoreTileNum - 1) * tileSize;
        if (bigCoreTailTileSize <= 0) bigCoreTailTileSize = tileSize;
    } else {
        // 大 reduce 情况：每个输出需要多个 tile
        int64_t tilesPerOutput = (reduceElements + tileSize - 1) / tileSize;
        // tailTileSize 是单个聚合最后一个 tile 的大小，与核心无关
        int64_t singleOutputTailTileSize = reduceElements - (tilesPerOutput - 1) * tileSize;
        if (singleOutputTailTileSize <= 0) singleOutputTailTileSize = tileSize;

        // 小核
        tileNum = coreOutputNum * tilesPerOutput;
        tailTileSize = singleOutputTailTileSize;

        // 大核
        bigCoreTileNum = (coreOutputNum + 1) * tilesPerOutput;
        bigCoreTailTileSize = singleOutputTailTileSize;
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
