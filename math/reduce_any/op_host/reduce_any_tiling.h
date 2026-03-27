
#include <cstdint>

#include "register/tilingdata_base.h"

namespace optiling {
constexpr uint32_t kReduceAnyMaxRank = 25;
constexpr uint32_t kReduceAnyPathCopy = 0;
constexpr uint32_t kReduceAnyPathContiguousTail = 1;
constexpr uint32_t kReduceAnyPathContiguousGeneric = 2;
constexpr uint32_t kReduceAnyPathGeneric = 3;

BEGIN_TILING_DATA_DEF(ReduceAnyTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, path_id);
  TILING_DATA_FIELD_DEF(uint32_t, block_dim);
  TILING_DATA_FIELD_DEF(uint32_t, keep_dims);
  TILING_DATA_FIELD_DEF(uint32_t, rank);
  TILING_DATA_FIELD_DEF(uint32_t, axes_num);
  TILING_DATA_FIELD_DEF(uint32_t, first_axis);
  TILING_DATA_FIELD_DEF(uint32_t, last_axis);
  TILING_DATA_FIELD_DEF(uint32_t, tail_rows_tile);
  TILING_DATA_FIELD_DEF(uint32_t, tail_reduce_tile);
  TILING_DATA_FIELD_DEF(uint32_t, tail_tmp_size);
  TILING_DATA_FIELD_DEF(uint32_t, generic_inner_tile);
  TILING_DATA_FIELD_DEF(uint32_t, generic_reduce_tile);
  TILING_DATA_FIELD_DEF(uint32_t, generic_tmp_size);
  TILING_DATA_FIELD_DEF(uint32_t, reserved0);
  TILING_DATA_FIELD_DEF(uint32_t, reserved1);
  TILING_DATA_FIELD_DEF(uint64_t, input_num);
  TILING_DATA_FIELD_DEF(uint64_t, output_num);
  TILING_DATA_FIELD_DEF(uint64_t, reduce_num);
  TILING_DATA_FIELD_DEF(uint64_t, outer);
  TILING_DATA_FIELD_DEF(uint64_t, inner);
  TILING_DATA_FIELD_DEF_ARR(int64_t, kReduceAnyMaxRank, dims);
  TILING_DATA_FIELD_DEF_ARR(int64_t, kReduceAnyMaxRank, strides);
  TILING_DATA_FIELD_DEF_ARR(int64_t, kReduceAnyMaxRank, axes);
  TILING_DATA_FIELD_DEF_ARR(int64_t, kReduceAnyMaxRank, reduce_mask);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(ReduceAny, ReduceAnyTilingData)
}
