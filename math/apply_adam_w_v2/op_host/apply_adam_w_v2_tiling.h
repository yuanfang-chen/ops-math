/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2024-2026. All rights reserved.
 */

#ifndef APPLY_ADAM_W_V2_TILING_H
#define APPLY_ADAM_W_V2_TILING_H

#include "apply_adam_w_v2_tiling_key.h"
#include "apply_adam_w_v2_tiling_data.h"

#include "op_api/aclnn_kernels/common/op_error_check.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/platform.h"
#include "opdev/shape_utils.h"
#include "opdev/tensor_view_utils.h"
#include "opdev/op_log.h"

using namespace op;

// 平台信息获取
static inline void GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    auto socVersion = GetCurrentPlatformInfo().GetSocVersion();
    ubSize = GetPlatformInfo(socVersion).GetUbSize();
    coreNum = GetPlatformInfo(socVersion).GetAicoreNum();
}

// 计算使用的核数
static inline uint32_t CalculateBlockDim(uint64_t totalLength, int64_t coreNum)
{
    // 最小数据量阈值：每个核至少处理 1024 个元素
    constexpr uint64_t MIN_ELEMENTS_PER_CORE = 1024;

    uint64_t neededCores = (totalLength + MIN_ELEMENTS_PER_CORE - 1) / MIN_ELEMENTS_PER_CORE;
    return std::min(neededCores, static_cast<uint64_t>(coreNum));
}

// 计算每个核内部的 tile 数量
static inline uint32_t CalculateTileNum(uint64_t blockLength, uint64_t ubSize, uint32_t elementSize)
{
    // 可用于单个 tile 的 UB 空间
    // 总 UB 需要分配给：4输入 + 3输出 + 8临时 = 15 个缓冲区
    // Double Buffer 需要乘以 2
    constexpr uint32_t BUFFER_COUNT = 15;
    constexpr uint32_t DOUBLE_BUFFER = 2;

    uint64_t availableUbPerTile = ubSize / (BUFFER_COUNT) / DOUBLE_BUFFER;
    uint32_t maxElementsPerTile = static_cast<uint32_t>(availableUbPerTile / elementSize);

    // 确保 tile 数量合理（建议 4-16 个）
    uint32_t tileNum = static_cast<uint32_t>((blockLength + maxElementsPerTile - 1) / maxElementsPerTile);
    tileNum = std::max(1U, std::min(tileNum, 16U));

    return tileNum;
}

#endif // APPLY_ADAM_W_V2_TILING_H
