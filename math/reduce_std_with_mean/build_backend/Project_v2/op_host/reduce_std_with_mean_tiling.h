#ifndef REDUCE_STD_WITH_MEAN_TILING_H
#define REDUCE_STD_WITH_MEAN_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
constexpr uint32_t REDUCE_STD_WITH_MEAN_MAX_DIMS = 16;

BEGIN_TILING_DATA_DEF(ReduceStdWithMeanTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, blockDim);
  TILING_DATA_FIELD_DEF(uint32_t, usedCoreNum);
  TILING_DATA_FIELD_DEF(uint32_t, dtypeKey);
  TILING_DATA_FIELD_DEF(uint32_t, dtypeBytes);
  TILING_DATA_FIELD_DEF(uint32_t, alignElems);
  TILING_DATA_FIELD_DEF(uint32_t, tileElems);
  TILING_DATA_FIELD_DEF(uint32_t, tailElems);
  TILING_DATA_FIELD_DEF(uint32_t, dimCount);
  TILING_DATA_FIELD_DEF(uint32_t, keepCount);
  TILING_DATA_FIELD_DEF(uint32_t, reduceCount);
  TILING_DATA_FIELD_DEF(uint32_t, isContiguous);
  TILING_DATA_FIELD_DEF(uint32_t, isReducePrefix);
  TILING_DATA_FIELD_DEF(uint32_t, isReduceMiddleContiguous);
  TILING_DATA_FIELD_DEF(uint32_t, unbiased);
  TILING_DATA_FIELD_DEF(uint32_t, keepdim);
  TILING_DATA_FIELD_DEF(uint32_t, invert);
  TILING_DATA_FIELD_DEF(int64_t, correction);
  TILING_DATA_FIELD_DEF(uint64_t, totalElems);
  TILING_DATA_FIELD_DEF(uint64_t, outputElems);
  TILING_DATA_FIELD_DEF(uint64_t, reduceElems);
  TILING_DATA_FIELD_DEF(uint64_t, outerElems);
  TILING_DATA_FIELD_DEF(uint64_t, innerElems);
  TILING_DATA_FIELD_DEF(uint32_t, middleSmallWorkspace);
  TILING_DATA_FIELD_DEF(uint64_t, workspaceStrideElems);
  TILING_DATA_FIELD_DEF(uint64_t, workspaceTotalElems);
  TILING_DATA_FIELD_DEF(float, invDenom);
  TILING_DATA_FIELD_DEF(float, epsilon);
  TILING_DATA_FIELD_DEF_ARR(uint64_t, REDUCE_STD_WITH_MEAN_MAX_DIMS, keepShape);
  TILING_DATA_FIELD_DEF_ARR(uint64_t, REDUCE_STD_WITH_MEAN_MAX_DIMS, keepStride);
  TILING_DATA_FIELD_DEF_ARR(uint64_t, REDUCE_STD_WITH_MEAN_MAX_DIMS, reduceShape);
  TILING_DATA_FIELD_DEF_ARR(uint64_t, REDUCE_STD_WITH_MEAN_MAX_DIMS, reduceStride);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(ReduceStdWithMeanCustom, ReduceStdWithMeanTilingData)
}  // namespace optiling

#endif  // REDUCE_STD_WITH_MEAN_TILING_H
