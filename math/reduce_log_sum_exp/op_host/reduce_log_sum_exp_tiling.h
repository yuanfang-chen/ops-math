/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file reduce_log_sum_exp_tiling.h
 * \brief tiling data for reduce_log_sum_exp
 */

#ifndef REDUCE_LOG_SUM_EXP_TILING_H_
#define REDUCE_LOG_SUM_EXP_TILING_H_

#include "register/tilingdata_base.h"

#include <cstdint>

namespace optiling {

constexpr uint32_t kReduceLogSumExpModeAllReduce = 1U;
constexpr uint32_t kReduceLogSumExpModeConsecutive = 2U;
constexpr uint32_t kReduceLogSumExpModeGeneric = 3U;

constexpr uint32_t kReduceLogSumExpDtypeFp16 = 0U;
constexpr uint32_t kReduceLogSumExpDtypeFp32 = 1U;
constexpr uint32_t kReduceLogSumExpDtypeBf16 = 2U;

constexpr uint32_t kReduceLogSumExpMaxRank = 16U;

BEGIN_TILING_DATA_DEF(ReduceLogSumExpTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, mode_key);
  TILING_DATA_FIELD_DEF(uint32_t, dtype_code);
  TILING_DATA_FIELD_DEF(uint32_t, keep_dims);
  TILING_DATA_FIELD_DEF(uint32_t, rank);
  TILING_DATA_FIELD_DEF(uint32_t, block_dim);
  TILING_DATA_FIELD_DEF(uint32_t, reserved0);
  TILING_DATA_FIELD_DEF(uint64_t, reduced_mask);
  TILING_DATA_FIELD_DEF(uint64_t, total_numel);
  TILING_DATA_FIELD_DEF(uint64_t, output_count);
  TILING_DATA_FIELD_DEF(uint64_t, reduce_count);
  TILING_DATA_FIELD_DEF(uint64_t, outer_size);
  TILING_DATA_FIELD_DEF(uint64_t, inner_size);
  TILING_DATA_FIELD_DEF_ARR(uint64_t, kReduceLogSumExpMaxRank, input_dims);
  TILING_DATA_FIELD_DEF_ARR(uint64_t, kReduceLogSumExpMaxRank, input_strides);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(ReduceLogSumExp, ReduceLogSumExpTilingData)
}  // namespace optiling

#endif  // REDUCE_LOG_SUM_EXP_TILING_H_
