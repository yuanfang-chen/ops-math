#ifndef REDUCE_LOG_SUM_EXP_TILING_H
#define REDUCE_LOG_SUM_EXP_TILING_H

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

#endif
