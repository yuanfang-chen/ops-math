#ifndef REDUCE_LOG_SUM_EXP_KERNEL_TILING_H
#define REDUCE_LOG_SUM_EXP_KERNEL_TILING_H

#include <cstdint>

namespace optiling {

constexpr uint32_t kReduceLogSumExpModeAllReduce = 1U;
constexpr uint32_t kReduceLogSumExpModeConsecutive = 2U;
constexpr uint32_t kReduceLogSumExpModeGeneric = 3U;

constexpr uint32_t kReduceLogSumExpDtypeFp16 = 0U;
constexpr uint32_t kReduceLogSumExpDtypeFp32 = 1U;
constexpr uint32_t kReduceLogSumExpDtypeBf16 = 2U;

constexpr uint32_t kReduceLogSumExpMaxRank = 16U;

struct ReduceLogSumExpTilingData {
  uint32_t mode_key;
  uint32_t dtype_code;
  uint32_t keep_dims;
  uint32_t rank;
  uint32_t block_dim;
  uint32_t reserved0;
  uint64_t reduced_mask;
  uint64_t total_numel;
  uint64_t output_count;
  uint64_t reduce_count;
  uint64_t outer_size;
  uint64_t inner_size;
  uint64_t input_dims[kReduceLogSumExpMaxRank];
  uint64_t input_strides[kReduceLogSumExpMaxRank];
};

}  // namespace optiling

#endif
