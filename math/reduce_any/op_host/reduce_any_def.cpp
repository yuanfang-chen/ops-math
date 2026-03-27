#include "reduce_any_tiling.h"
#include "register/op_def_registry.h"
#include "register/op_impl_registry.h"
#include "tiling/tiling_api.h"
#include "tiling/platform/platform_ascendc.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <vector>

namespace {
using DimsArray = std::array<int64_t, optiling::kReduceAnyMaxRank>;
constexpr size_t kMaxRank = optiling::kReduceAnyMaxRank;
constexpr uint64_t kReduceAnyOutputCacheLineBytes = 64ULL;
constexpr uint64_t kReduceAnyUbAlignBytes = 32ULL;
constexpr uint64_t kReduceAnyUbSafetyBytes = 4ULL * 1024ULL;

struct ReduceAxesInfo {
  DimsArray values {};
  size_t count = 0;
  bool has_value = false;
  bool is_noop = false;
};

struct FastPathTileConfig {
  uint32_t major_tile = 1;
  uint32_t reduce_tile = 1;
  uint32_t tmp_size = 0;
};

struct ReduceAnyMeta {
  DimsArray dims {};
  DimsArray strides {};
  DimsArray axes {};
  DimsArray reduce_mask {};
  uint32_t rank = 0;
  uint32_t axes_num = 0;
  uint32_t keep_dims = 0;
  uint32_t first_axis = 0;
  uint32_t last_axis = 0;
  uint32_t path_id = optiling::kReduceAnyPathCopy;
  uint32_t block_dim = 1;
  uint64_t input_num = 1;
  uint64_t output_num = 1;
  uint64_t reduce_num = 1;
  uint64_t outer = 1;
  uint64_t inner = 1;
  FastPathTileConfig tail_tile {};
  FastPathTileConfig generic_tile {};
};

inline uint64_t DivCeilU64(uint64_t value, uint64_t divisor) {
  if (divisor == 0U) {
    return 0U;
  }
  return (value + divisor - 1U) / divisor;
}

inline uint32_t ClampToU32(uint64_t value) {
  if (value == 0U) {
    return 1U;
  }
  if (value > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
    return std::numeric_limits<uint32_t>::max();
  }
  return static_cast<uint32_t>(value);
}

inline uint64_t AlignUpU64(uint64_t value, uint64_t align) {
  if (align == 0U) {
    return value;
  }
  return DivCeilU64(value, align) * align;
}

inline uint64_t AlignDownU64(uint64_t value, uint64_t align) {
  if (align == 0U) {
    return value;
  }
  return (value / align) * align;
}

inline bool SafeMulU64(uint64_t lhs, uint64_t rhs, uint64_t &out) {
  if (lhs == 0U || rhs == 0U) {
    out = 0U;
    return true;
  }
  if (lhs > std::numeric_limits<uint64_t>::max() / rhs) {
    return false;
  }
  out = lhs * rhs;
  return true;
}

bool GetKeepDims(const gert::RuntimeAttrs *attrs) {
  if (attrs == nullptr) {
    return false;
  }
  const bool *keep_dims = attrs->GetBool(0);
  return (keep_dims == nullptr) ? false : *keep_dims;
}

uint32_t GetAvailableCoreNum(gert::TilingContext *context) {
  if (context == nullptr) {
    return 1U;
  }

  platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
  uint64_t core_num = platform.GetCoreNum();
  if (core_num == 0U) {
    core_num = static_cast<uint64_t>(platform.GetCoreNumAiv());
  }
  if (core_num == 0U) {
    core_num = static_cast<uint64_t>(platform.GetCoreNumAic());
  }
  return ClampToU32(core_num);
}

uint64_t GetAvailableUbSize(gert::TilingContext *context) {
  if (context == nullptr) {
    return 0U;
  }

  platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
  uint64_t ub_size = 0U;
  platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub_size);
  return ub_size;
}

ge::graphStatus NormalizeAxesFromTensor(const gert::Tensor *axes_tensor,
                                        const gert::Shape *axes_shape,
                                        const int64_t rank,
                                        ReduceAxesInfo &axes_info) {
  axes_info = ReduceAxesInfo {};
  if (rank < 0 || static_cast<size_t>(rank) > kMaxRank) {
    return ge::GRAPH_PARAM_INVALID;
  }

  int64_t axes_num = -1;
  if (axes_tensor != nullptr) {
    axes_num = axes_tensor->GetShapeSize();
  } else if (axes_shape != nullptr) {
    axes_num = axes_shape->GetShapeSize();
  }
  if (axes_num < 0) {
    return ge::GRAPH_PARAM_INVALID;
  }
  if (axes_num == 0) {
    axes_info.has_value = true;
    axes_info.is_noop = true;
    return ge::GRAPH_SUCCESS;
  }

  if (axes_tensor == nullptr || axes_tensor->GetAddr() == nullptr) {
    return ge::GRAPH_FAILED;
  }

  std::vector<int64_t> normalized_axes;
  normalized_axes.reserve(static_cast<size_t>(axes_num));
  auto append_axis = [&](int64_t axis) -> ge::graphStatus {
    if (axis < -rank || axis >= rank) {
      return ge::GRAPH_PARAM_INVALID;
    }
    if (axis < 0) {
      axis += rank;
    }
    normalized_axes.push_back(axis);
    return ge::GRAPH_SUCCESS;
  };

  switch (axes_tensor->GetDataType()) {
    case ge::DT_INT32: {
      const int32_t *axes_data = axes_tensor->GetData<int32_t>();
      if (axes_data == nullptr) {
        return ge::GRAPH_FAILED;
      }
      for (int64_t i = 0; i < axes_num; ++i) {
        const ge::graphStatus status = append_axis(static_cast<int64_t>(axes_data[i]));
        if (status != ge::GRAPH_SUCCESS) {
          return status;
        }
      }
      break;
    }
    case ge::DT_INT64: {
      const int64_t *axes_data = axes_tensor->GetData<int64_t>();
      if (axes_data == nullptr) {
        return ge::GRAPH_FAILED;
      }
      for (int64_t i = 0; i < axes_num; ++i) {
        const ge::graphStatus status = append_axis(axes_data[i]);
        if (status != ge::GRAPH_SUCCESS) {
          return status;
        }
      }
      break;
    }
    default:
      return ge::GRAPH_PARAM_INVALID;
  }

  std::sort(normalized_axes.begin(), normalized_axes.end());
  normalized_axes.erase(std::unique(normalized_axes.begin(), normalized_axes.end()), normalized_axes.end());
  if (normalized_axes.size() > kMaxRank) {
    return ge::GRAPH_PARAM_INVALID;
  }

  axes_info.has_value = true;
  axes_info.is_noop = normalized_axes.empty();
  axes_info.count = normalized_axes.size();
  for (size_t i = 0; i < normalized_axes.size(); ++i) {
    axes_info.values[i] = normalized_axes[i];
  }
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus NormalizeAxesFromTensor(const gert::Tensor *axes_tensor,
                                        const gert::StorageShape *axes_shape,
                                        const int64_t rank,
                                        ReduceAxesInfo &axes_info) {
  const gert::Shape *runtime_shape = (axes_shape == nullptr) ? nullptr : &axes_shape->GetStorageShape();
  return NormalizeAxesFromTensor(axes_tensor, runtime_shape, rank, axes_info);
}

ge::graphStatus InferReduceAnyOutputShape(const gert::Shape &input_shape,
                                          const ReduceAxesInfo &axes_info,
                                          const bool keep_dims,
                                          gert::Shape *output_shape) {
  if (output_shape == nullptr) {
    return ge::GRAPH_FAILED;
  }
  if (!axes_info.has_value) {
    return ge::GRAPH_FAILED;
  }
  if (axes_info.is_noop) {
    *output_shape = input_shape;
    return ge::GRAPH_SUCCESS;
  }

  const size_t rank = input_shape.GetDimNum();
  std::array<bool, kMaxRank> reduced {};
  for (size_t i = 0; i < axes_info.count; ++i) {
    reduced[static_cast<size_t>(axes_info.values[i])] = true;
  }

  gert::Shape out_shape;
  if (keep_dims) {
    out_shape.SetDimNum(rank);
    for (size_t i = 0; i < rank; ++i) {
      out_shape[i] = reduced[i] ? 1 : input_shape.GetDim(i);
    }
  } else {
    for (size_t i = 0; i < rank; ++i) {
      if (!reduced[i]) {
        out_shape.AppendDim(input_shape.GetDim(i));
      }
    }
    if (axes_info.count == rank) {
      out_shape.SetScalar();
    }
  }

  *output_shape = out_shape;
  return ge::GRAPH_SUCCESS;
}

bool BuildMeta(const gert::Shape &shape, const ReduceAxesInfo &axes_info, bool keep_dims, ReduceAnyMeta &meta) {
  meta = ReduceAnyMeta {};
  const int64_t rank = shape.GetDimNum();
  if (rank < 0 || static_cast<size_t>(rank) > kMaxRank) {
    return false;
  }

  meta.rank = static_cast<uint32_t>(rank);
  meta.keep_dims = keep_dims ? 1U : 0U;
  meta.axes_num = static_cast<uint32_t>(axes_info.count);
  for (uint32_t i = 0; i < meta.rank; ++i) {
    const int64_t dim = shape.GetDim(i);
    if (dim < 0) {
      return false;
    }
    meta.dims[i] = dim;
    if (!SafeMulU64(meta.input_num, static_cast<uint64_t>(dim), meta.input_num)) {
      return false;
    }
  }

  if (meta.rank != 0U) {
    meta.strides[meta.rank - 1] = 1;
    for (int32_t i = static_cast<int32_t>(meta.rank) - 2; i >= 0; --i) {
      uint64_t stride = 0U;
      if (!SafeMulU64(static_cast<uint64_t>(meta.strides[static_cast<size_t>(i + 1)]),
                      static_cast<uint64_t>(meta.dims[static_cast<size_t>(i + 1)]), stride)) {
        return false;
      }
      meta.strides[static_cast<size_t>(i)] = static_cast<int64_t>(stride);
    }
  }

  for (uint32_t i = 0; i < meta.axes_num; ++i) {
    const int64_t axis = axes_info.values[i];
    meta.axes[i] = axis;
    meta.reduce_mask[static_cast<size_t>(axis)] = 1;
  }

  if (meta.axes_num == 0U) {
    meta.output_num = meta.input_num;
    meta.reduce_num = 1U;
    meta.outer = 1U;
    meta.inner = meta.input_num;
    meta.path_id = optiling::kReduceAnyPathCopy;
    return true;
  }

  meta.output_num = 1U;
  for (uint32_t i = 0; i < meta.rank; ++i) {
    if (meta.reduce_mask[i] != 0) {
      continue;
    }
    if (!SafeMulU64(meta.output_num, static_cast<uint64_t>(meta.dims[i]), meta.output_num)) {
      return false;
    }
  }

  meta.reduce_num = 1U;
  for (uint32_t i = 0; i < meta.axes_num; ++i) {
    const uint32_t axis = static_cast<uint32_t>(meta.axes[i]);
    if (!SafeMulU64(meta.reduce_num, static_cast<uint64_t>(meta.dims[axis]), meta.reduce_num)) {
      return false;
    }
  }

  meta.first_axis = static_cast<uint32_t>(meta.axes[0]);
  meta.last_axis = static_cast<uint32_t>(meta.axes[meta.axes_num - 1]);

  bool contiguous_axes = true;
  for (uint32_t i = 1; i < meta.axes_num; ++i) {
    if (meta.axes[i] != meta.axes[i - 1] + 1) {
      contiguous_axes = false;
      break;
    }
  }

  meta.outer = 1U;
  for (uint32_t i = 0; i < meta.first_axis; ++i) {
    if (!SafeMulU64(meta.outer, static_cast<uint64_t>(meta.dims[i]), meta.outer)) {
      return false;
    }
  }

  meta.inner = 1U;
  for (uint32_t i = meta.last_axis + 1; i < meta.rank; ++i) {
    if (!SafeMulU64(meta.inner, static_cast<uint64_t>(meta.dims[i]), meta.inner)) {
      return false;
    }
  }

  if (!contiguous_axes) {
    meta.path_id = optiling::kReduceAnyPathGeneric;
    return true;
  }

  meta.path_id = (meta.inner == 1U) ? optiling::kReduceAnyPathContiguousTail
                                    : optiling::kReduceAnyPathContiguousGeneric;
  return true;
}

std::vector<uint32_t> BuildTileCandidates(uint64_t limit) {
  std::vector<uint32_t> candidates;
  if (limit == 0U) {
    candidates.push_back(1U);
    return candidates;
  }

  limit = std::min<uint64_t>(limit, static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()));
  uint64_t current = limit;
  while (true) {
    const uint32_t value = ClampToU32(current);
    if (candidates.empty() || candidates.back() != value) {
      candidates.push_back(value);
    }
    if (current <= 1U) {
      break;
    }
    const uint64_t aligned = AlignDownU64(current, kReduceAnyUbAlignBytes);
    if (aligned != 0U && aligned != current) {
      const uint32_t aligned_u32 = ClampToU32(aligned);
      if (candidates.empty() || candidates.back() != aligned_u32) {
        candidates.push_back(aligned_u32);
      }
    }
    current = current / 2U;
    if (current == 0U) {
      current = 1U;
    }
  }
  return candidates;
}

bool QueryReduceAnyTmpSize(uint32_t dim0, uint32_t dim1, AscendC::ReducePattern pattern, uint32_t &tmp_size) {
  if (dim0 == 0U || dim1 == 0U) {
    return false;
  }

  uint32_t max_value = 0U;
  uint32_t min_value = 0U;
  const ge::Shape shape({static_cast<int64_t>(dim0), static_cast<int64_t>(dim1)});
  AscendC::GetReduceAnyMaxMinTmpSize(shape, ge::DT_UINT8, pattern, true, true, max_value, min_value);
  (void)min_value;
  tmp_size = static_cast<uint32_t>(AlignUpU64(max_value, kReduceAnyUbAlignBytes));
  return true;
}

bool FitsTailTile(uint64_t ub_size, uint32_t rows_tile, uint32_t reduce_tile, uint32_t &tmp_size) {
  if (!QueryReduceAnyTmpSize(rows_tile, reduce_tile, AscendC::ReducePattern::AR, tmp_size)) {
    return false;
  }

  uint64_t src_bytes = 0U;
  if (!SafeMulU64(static_cast<uint64_t>(rows_tile), AlignUpU64(reduce_tile, kReduceAnyUbAlignBytes), src_bytes)) {
    return false;
  }
  const uint64_t dst_bytes = AlignUpU64(rows_tile, kReduceAnyUbAlignBytes) * 2U;
  const uint64_t total_bytes = src_bytes + dst_bytes + static_cast<uint64_t>(tmp_size) + kReduceAnyUbSafetyBytes;
  if (total_bytes < src_bytes) {
    return false;
  }
  return total_bytes <= ub_size;
}

bool FitsGenericTile(uint64_t ub_size, uint32_t reduce_tile, uint32_t inner_tile, uint32_t &tmp_size) {
  if (!QueryReduceAnyTmpSize(reduce_tile, inner_tile, AscendC::ReducePattern::RA, tmp_size)) {
    return false;
  }

  uint64_t src_bytes = 0U;
  if (!SafeMulU64(static_cast<uint64_t>(reduce_tile), AlignUpU64(inner_tile, kReduceAnyUbAlignBytes), src_bytes)) {
    return false;
  }
  const uint64_t dst_bytes = AlignUpU64(inner_tile, kReduceAnyUbAlignBytes) * 2U;
  const uint64_t total_bytes = src_bytes + dst_bytes + static_cast<uint64_t>(tmp_size) + kReduceAnyUbSafetyBytes;
  if (total_bytes < src_bytes) {
    return false;
  }
  return total_bytes <= ub_size;
}

FastPathTileConfig SelectTailTile(gert::TilingContext *context, const ReduceAnyMeta &meta) {
  FastPathTileConfig best {};
  const uint64_t ub_size = GetAvailableUbSize(context);
  if (ub_size <= kReduceAnyUbSafetyBytes || meta.output_num == 0U || meta.reduce_num == 0U) {
    best.major_tile = 0U;
    best.reduce_tile = 0U;
    return best;
  }

  const uint64_t max_rows = std::min<uint64_t>(meta.output_num, static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()));
  const uint64_t max_reduce = std::min<uint64_t>(meta.reduce_num, static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()));
  const auto reduce_candidates = BuildTileCandidates(max_reduce);

  uint64_t best_score = 0U;
  for (uint32_t reduce_tile : reduce_candidates) {
    uint64_t low = 1U;
    uint64_t high = max_rows;
    uint32_t best_rows = 0U;
    uint32_t best_tmp = 0U;
    while (low <= high) {
      const uint64_t mid = low + (high - low) / 2U;
      uint32_t current_tmp = 0U;
      if (FitsTailTile(ub_size, ClampToU32(mid), reduce_tile, current_tmp)) {
        best_rows = ClampToU32(mid);
        best_tmp = current_tmp;
        low = mid + 1U;
      } else {
        if (mid == 0U) {
          break;
        }
        high = mid - 1U;
      }
    }

    if (best_rows == 0U) {
      continue;
    }
    const uint64_t score = static_cast<uint64_t>(best_rows) * static_cast<uint64_t>(reduce_tile);
    if (score > best_score ||
        (score == best_score && reduce_tile > best.reduce_tile) ||
        (score == best_score && reduce_tile == best.reduce_tile && best_rows > best.major_tile)) {
      best.major_tile = best_rows;
      best.reduce_tile = reduce_tile;
      best.tmp_size = best_tmp;
      best_score = score;
    }
  }
  return best;
}

FastPathTileConfig SelectGenericTile(gert::TilingContext *context, const ReduceAnyMeta &meta) {
  FastPathTileConfig best {};
  const uint64_t ub_size = GetAvailableUbSize(context);
  if (ub_size <= kReduceAnyUbSafetyBytes || meta.inner == 0U || meta.reduce_num == 0U) {
    best.major_tile = 0U;
    best.reduce_tile = 0U;
    return best;
  }

  const uint64_t max_inner = std::min<uint64_t>(meta.inner, static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()));
  const uint64_t max_reduce = std::min<uint64_t>(meta.reduce_num, static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()));
  const auto inner_candidates = BuildTileCandidates(max_inner);

  uint64_t best_score = 0U;
  for (uint32_t inner_tile : inner_candidates) {
    uint64_t low = 1U;
    uint64_t high = max_reduce;
    uint32_t best_reduce = 0U;
    uint32_t best_tmp = 0U;
    while (low <= high) {
      const uint64_t mid = low + (high - low) / 2U;
      uint32_t current_tmp = 0U;
      if (FitsGenericTile(ub_size, ClampToU32(mid), inner_tile, current_tmp)) {
        best_reduce = ClampToU32(mid);
        best_tmp = current_tmp;
        low = mid + 1U;
      } else {
        if (mid == 0U) {
          break;
        }
        high = mid - 1U;
      }
    }

    if (best_reduce == 0U) {
      continue;
    }
    const uint64_t score = static_cast<uint64_t>(best_reduce) * static_cast<uint64_t>(inner_tile);
    if (score > best_score ||
        (score == best_score && inner_tile > best.major_tile) ||
        (score == best_score && inner_tile == best.major_tile && best_reduce > best.reduce_tile)) {
      best.major_tile = inner_tile;
      best.reduce_tile = best_reduce;
      best.tmp_size = best_tmp;
      best_score = score;
    }
  }
  return best;
}

uint32_t SelectBlockDim(gert::TilingContext *context, const ReduceAnyMeta &meta) {
  const uint64_t work_items = (meta.path_id == optiling::kReduceAnyPathCopy) ? meta.input_num : meta.output_num;
  if (work_items == 0U) {
    return 1U;
  }

  // bool 输出按字节落到 GM。按 64B cache line 切 work，避免多核写同一条 cache line。
  const uint64_t work_cache_lines = DivCeilU64(work_items, kReduceAnyOutputCacheLineBytes);
  const uint32_t core_num = GetAvailableCoreNum(context);
  const uint64_t block_dim = std::min<uint64_t>(static_cast<uint64_t>(core_num), work_cache_lines);
  return ClampToU32(block_dim);
}

void SelectFastPathTiles(gert::TilingContext *context, ReduceAnyMeta &meta) {
  if (meta.path_id == optiling::kReduceAnyPathContiguousTail) {
    meta.tail_tile = SelectTailTile(context, meta);
    if (meta.tail_tile.major_tile == 0U || meta.tail_tile.reduce_tile == 0U) {
      meta.path_id = optiling::kReduceAnyPathGeneric;
    }
    return;
  }
  if (meta.path_id == optiling::kReduceAnyPathContiguousGeneric) {
    // inner 太窄时，高阶 ReduceAny 的调度开销会盖过收益，直接回退到通用路径更稳。
    if (meta.inner < kReduceAnyUbAlignBytes) {
      meta.path_id = optiling::kReduceAnyPathGeneric;
      return;
    }
    meta.generic_tile = SelectGenericTile(context, meta);
    if (meta.generic_tile.major_tile == 0U || meta.generic_tile.reduce_tile == 0U) {
      meta.path_id = optiling::kReduceAnyPathGeneric;
    }
  }
}

void FillTilingData(optiling::ReduceAnyTilingData &tiling, const ReduceAnyMeta &meta) {
  tiling.set_path_id(meta.path_id);
  tiling.set_block_dim(meta.block_dim);
  tiling.set_keep_dims(meta.keep_dims);
  tiling.set_rank(meta.rank);
  tiling.set_axes_num(meta.axes_num);
  tiling.set_first_axis(meta.first_axis);
  tiling.set_last_axis(meta.last_axis);
  tiling.set_tail_rows_tile(meta.tail_tile.major_tile);
  tiling.set_tail_reduce_tile(meta.tail_tile.reduce_tile);
  tiling.set_tail_tmp_size(meta.tail_tile.tmp_size);
  tiling.set_generic_inner_tile(meta.generic_tile.major_tile);
  tiling.set_generic_reduce_tile(meta.generic_tile.reduce_tile);
  tiling.set_generic_tmp_size(meta.generic_tile.tmp_size);
  tiling.set_reserved0(0U);
  tiling.set_reserved1(0U);
  tiling.set_input_num(meta.input_num);
  tiling.set_output_num(meta.output_num);
  tiling.set_reduce_num(meta.reduce_num);
  tiling.set_outer(meta.outer);
  tiling.set_inner(meta.inner);
  auto dims = meta.dims;
  auto strides = meta.strides;
  auto axes = meta.axes;
  auto reduce_mask = meta.reduce_mask;
  tiling.set_dims(dims.data());
  tiling.set_strides(strides.data());
  tiling.set_axes(axes.data());
  tiling.set_reduce_mask(reduce_mask.data());
}
}  // namespace

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext *context) {
  if (context == nullptr) {
    return ge::GRAPH_FAILED;
  }
  const gert::StorageShape *x_shape = context->GetInputShape(0);
  if (x_shape == nullptr) {
    return ge::GRAPH_FAILED;
  }
  const auto &storage = x_shape->GetStorageShape();
  const int64_t rank = static_cast<int64_t>(storage.GetDimNum());
  if (rank < 0 || static_cast<size_t>(rank) > kMaxRank) {
    return ge::GRAPH_PARAM_INVALID;
  }

  const bool keep_dims = GetKeepDims(context->GetAttrs());
  ReduceAxesInfo axes_info;
  const ge::graphStatus axes_status =
      NormalizeAxesFromTensor(context->GetInputTensor(1), context->GetInputShape(1), rank, axes_info);
  if (axes_status != ge::GRAPH_SUCCESS) {
    return axes_status;
  }

  gert::Shape output_shape;
  const ge::graphStatus infer_status = InferReduceAnyOutputShape(storage, axes_info, keep_dims, &output_shape);
  if (infer_status != ge::GRAPH_SUCCESS) {
    return infer_status;
  }
  (void)output_shape;

  ReduceAnyMeta meta;
  if (!BuildMeta(storage, axes_info, keep_dims, meta)) {
    return ge::GRAPH_FAILED;
  }
  SelectFastPathTiles(context, meta);
  meta.block_dim = SelectBlockDim(context, meta);
  ReduceAnyTilingData tiling;
  FillTilingData(tiling, meta);

  context->SetBlockDim(meta.block_dim);
  tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
  context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
  return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext *context) {
  if (context == nullptr) {
    return ge::GRAPH_FAILED;
  }
  const gert::Shape *x_shape = context->GetInputShape(0);
  gert::Shape *y_shape = context->GetOutputShape(0);
  if (x_shape == nullptr || y_shape == nullptr) {
    return ge::GRAPH_FAILED;
  }

  const bool keep_dims = GetKeepDims(context->GetAttrs());
  ReduceAxesInfo axes_info;
  const ge::graphStatus axes_status =
      NormalizeAxesFromTensor(context->GetInputTensor(1), context->GetInputShape(1),
                              static_cast<int64_t>(x_shape->GetDimNum()), axes_info);
  if (axes_status != ge::GRAPH_SUCCESS) {
    return axes_status;
  }
  return InferReduceAnyOutputShape(*x_shape, axes_info, keep_dims, y_shape);
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext *context) {
  if (context == nullptr) {
    return ge::GRAPH_FAILED;
  }
  context->SetOutputDataType(0, ge::DT_BOOL);
  return ge::GRAPH_SUCCESS;
}
}  // namespace ge

#ifndef OP_TILING_LIB
#ifndef REDUCE_ANY_AXES_DATATYPES
#define REDUCE_ANY_AXES_DATATYPES {ge::DT_INT32, ge::DT_INT64}
#endif

#ifndef REDUCE_ANY_AXES_VALUE_DEPEND
#define REDUCE_ANY_AXES_VALUE_DEPEND OPTIONAL
#endif

namespace ops {
class ReduceAny : public OpDef {
 public:
  explicit ReduceAny(const char *name) : OpDef(name) {
    this->Input("x")
        .ParamType(REQUIRED)
        .DataType({ge::DT_BOOL})
        .Format({ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND});
    this->Input("axes")
        .ParamType(REQUIRED)
        .DataType(REDUCE_ANY_AXES_DATATYPES)
        .Format({ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND})
        .ValueDepend(REDUCE_ANY_AXES_VALUE_DEPEND);
    this->Output("y")
        .ParamType(REQUIRED)
        .DataType({ge::DT_BOOL})
        .Format({ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND});
    this->Attr("keep_dims").AttrType(OPTIONAL).Bool(false);

    this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);

    OpAICoreConfig aicoreConfig;
    aicoreConfig.DynamicCompileStaticFlag(true)
        .DynamicRankSupportFlag(true)
        .DynamicShapeSupportFlag(true)
        .ExtendCfgInfo("softsync.flag", "true");
    this->AICore().SetTiling(optiling::TilingFunc).AddConfig("ascend910b", aicoreConfig);
  }
};

OP_ADD(ReduceAny);
}  // namespace ops

#undef REDUCE_ANY_AXES_DATATYPES
#undef REDUCE_ANY_AXES_VALUE_DEPEND
#endif

IMPL_OP(ReduceAny).InferShape(ge::InferShape).InferDataType(ge::InferDataType).Tiling(optiling::TilingFunc);
