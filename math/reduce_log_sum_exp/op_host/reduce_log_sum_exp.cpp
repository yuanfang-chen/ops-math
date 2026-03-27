#if __has_include("reduce_log_sum_exp_tiling.h")
#include "reduce_log_sum_exp_tiling.h"
#else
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

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

namespace optiling {
template <typename T>
bool NormalizeAxesFromTensor(const gert::Tensor *axes_tensor, int64_t rank, std::vector<int64_t> &normalized_axes)
{
  normalized_axes.clear();
  if (axes_tensor == nullptr || rank < 0 || rank > static_cast<int64_t>(kReduceLogSumExpMaxRank)) {
    return false;
  }

  const int64_t axes_num = axes_tensor->GetShapeSize();
  if (axes_num < 0) {
    return false;
  }
  if (axes_num == 0) {
    normalized_axes.reserve(static_cast<size_t>(rank));
    for (int64_t axis = 0; axis < rank; ++axis) {
      normalized_axes.push_back(axis);
    }
    return true;
  }

  const T *axes_data = axes_tensor->GetData<T>();
  if (axes_data == nullptr) {
    return false;
  }

  std::vector<uint8_t> seen(static_cast<size_t>(rank), 0U);
  normalized_axes.reserve(static_cast<size_t>(axes_num));
  for (int64_t i = 0; i < axes_num; ++i) {
    int64_t axis = static_cast<int64_t>(axes_data[i]);
    if (axis < 0) {
      axis += rank;
    }
    if (axis < 0 || axis >= rank) {
      return false;
    }
    if (seen[static_cast<size_t>(axis)] != 0U) {
      continue;
    }
    seen[static_cast<size_t>(axis)] = 1U;
    normalized_axes.push_back(axis);
  }
  std::sort(normalized_axes.begin(), normalized_axes.end());
  return true;
}

inline bool GetNormalizedAxes(const gert::Tensor *axes_tensor, int64_t rank, std::vector<int64_t> &normalized_axes)
{
  if (axes_tensor == nullptr) {
    return false;
  }
  switch (axes_tensor->GetDataType()) {
    case ge::DT_INT32:
      return NormalizeAxesFromTensor<int32_t>(axes_tensor, rank, normalized_axes);
    case ge::DT_INT64:
      return NormalizeAxesFromTensor<int64_t>(axes_tensor, rank, normalized_axes);
    default:
      return false;
  }
}

inline bool GetKeepDimsAttr(const gert::RuntimeAttrs *attrs, bool default_value = false)
{
  if (attrs == nullptr) {
    return default_value;
  }
  const bool *keep_dims_ptr = attrs->GetBool(0);
  if (keep_dims_ptr == nullptr) {
    return default_value;
  }
  return *keep_dims_ptr;
}

inline uint32_t GetDtypeCode(ge::DataType data_type)
{
  switch (data_type) {
    case ge::DT_FLOAT16:
      return kReduceLogSumExpDtypeFp16;
    case ge::DT_FLOAT:
      return kReduceLogSumExpDtypeFp32;
    case ge::DT_BF16:
      return kReduceLogSumExpDtypeBf16;
    default:
      return kReduceLogSumExpDtypeFp32;
  }
}

inline uint32_t GetDtypeBytes(ge::DataType data_type)
{
  switch (data_type) {
    case ge::DT_FLOAT:
      return 4U;
    case ge::DT_FLOAT16:
    case ge::DT_BF16:
      return 2U;
    default:
      return 4U;
  }
}

inline uint64_t GetAllReduceMinElemsPerCore(ge::DataType data_type)
{
  constexpr uint64_t kMinBytesPerCore = 4096U;
  const uint64_t dtype_bytes = static_cast<uint64_t>(GetDtypeBytes(data_type));
  return std::max<uint64_t>(1U, kMinBytesPerCore / std::max<uint64_t>(1U, dtype_bytes));
}

inline uint32_t FloorPow2U32(uint64_t value)
{
  uint32_t result = 1U;
  while ((static_cast<uint64_t>(result) << 1U) <= value) {
    result <<= 1U;
  }
  return result;
}

template <typename TShape>
bool FillDimsAndStrides(const TShape &shape, std::array<uint64_t, kReduceLogSumExpMaxRank> &dims,
                        std::array<uint64_t, kReduceLogSumExpMaxRank> &strides, uint64_t &total_numel)
{
  dims.fill(1U);
  strides.fill(0U);

  const int64_t rank = static_cast<int64_t>(shape.GetDimNum());
  if (rank < 0 || rank > static_cast<int64_t>(kReduceLogSumExpMaxRank)) {
    return false;
  }

  if (rank == 0) {
    total_numel = 1U;
    return true;
  }

  uint64_t running_stride = 1U;
  total_numel = 1U;
  for (int64_t axis = rank - 1; axis >= 0; --axis) {
    const int64_t dim = shape.GetDim(static_cast<size_t>(axis));
    if (dim < 0) {
      return false;
    }
    dims[static_cast<size_t>(axis)] = static_cast<uint64_t>(dim);
    strides[static_cast<size_t>(axis)] = running_stride;
    running_stride *= static_cast<uint64_t>(dim);
    total_numel *= static_cast<uint64_t>(dim);
  }
  return true;
}

inline uint64_t BuildReducedMask(const std::vector<int64_t> &normalized_axes)
{
  uint64_t reduced_mask = 0U;
  for (const int64_t axis : normalized_axes) {
    reduced_mask |= (1ULL << static_cast<uint64_t>(axis));
  }
  return reduced_mask;
}

inline bool IsConsecutiveAxes(const std::vector<int64_t> &normalized_axes)
{
  if (normalized_axes.empty()) {
    return true;
  }
  for (size_t i = 1; i < normalized_axes.size(); ++i) {
    if (normalized_axes[i] != normalized_axes[i - 1] + 1) {
      return false;
    }
  }
  return true;
}

inline uint64_t ProductForAxes(const std::array<uint64_t, kReduceLogSumExpMaxRank> &dims, const std::vector<int64_t> &axes)
{
  uint64_t product = 1U;
  for (const int64_t axis : axes) {
    product *= dims[static_cast<size_t>(axis)];
  }
  return product;
}

inline uint64_t ProductForRange(const std::array<uint64_t, kReduceLogSumExpMaxRank> &dims, int64_t begin, int64_t end)
{
  uint64_t product = 1U;
  for (int64_t axis = begin; axis < end; ++axis) {
    product *= dims[static_cast<size_t>(axis)];
  }
  return product;
}

inline uint64_t AlignUpU64(uint64_t value, uint64_t align)
{
  if (align == 0U) {
    return value;
  }
  return (value + align - 1U) / align * align;
}

inline void SaveTiling(gert::TilingContext *context, ReduceLogSumExpTilingData &tiling)
{
  tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
  context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
}

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
  if (context == nullptr) {
    return ge::GRAPH_FAILED;
  }

  const gert::StorageShape *x_shape = context->GetInputShape(0);
  const gert::Tensor *axes_tensor = context->GetInputTensor(1);
  const auto *x_desc = context->GetInputDesc(0);
  if (x_shape == nullptr || axes_tensor == nullptr || x_desc == nullptr) {
    return ge::GRAPH_FAILED;
  }

  const auto &storage_shape = x_shape->GetStorageShape();
  const int64_t rank = static_cast<int64_t>(storage_shape.GetDimNum());
  if (rank < 0 || rank > static_cast<int64_t>(kReduceLogSumExpMaxRank)) {
    return ge::GRAPH_PARAM_INVALID;
  }

  std::vector<int64_t> normalized_axes;
  if (!GetNormalizedAxes(axes_tensor, rank, normalized_axes)) {
    return ge::GRAPH_PARAM_INVALID;
  }

  std::array<uint64_t, kReduceLogSumExpMaxRank> dims;
  std::array<uint64_t, kReduceLogSumExpMaxRank> strides;
  uint64_t total_numel = 1U;
  if (!FillDimsAndStrides(storage_shape, dims, strides, total_numel)) {
    return ge::GRAPH_PARAM_INVALID;
  }

  const bool keep_dims = GetKeepDimsAttr(context->GetAttrs());
  const uint64_t reduced_mask = BuildReducedMask(normalized_axes);
  uint64_t reduce_count = ProductForAxes(dims, normalized_axes);
  uint64_t output_count = 1U;
  for (int64_t axis = 0; axis < rank; ++axis) {
    if ((reduced_mask & (1ULL << static_cast<uint64_t>(axis))) == 0U) {
      output_count *= dims[static_cast<size_t>(axis)];
    }
  }
  if (normalized_axes.size() == static_cast<size_t>(rank)) {
    output_count = 1U;
    reduce_count = total_numel;
  }

  uint64_t outer_size = 1U;
  uint64_t inner_size = 1U;
  uint32_t mode_key = kReduceLogSumExpModeGeneric;
  if (normalized_axes.size() == static_cast<size_t>(rank)) {
    mode_key = kReduceLogSumExpModeAllReduce;
  } else if (IsConsecutiveAxes(normalized_axes)) {
    mode_key = kReduceLogSumExpModeConsecutive;
    if (!normalized_axes.empty()) {
      const int64_t begin_axis = normalized_axes.front();
      const int64_t end_axis = normalized_axes.back() + 1;
      outer_size = ProductForRange(dims, 0, begin_axis);
      inner_size = ProductForRange(dims, end_axis, rank);
    }
  }
  platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
  uint32_t block_dim = static_cast<uint32_t>(platform.GetCoreNumAiv());
  if (block_dim == 0U) {
    block_dim = platform.GetCoreNum();
  }
  if (block_dim == 0U) {
    block_dim = static_cast<uint32_t>(platform.GetCoreNumAic());
  }
  if (block_dim == 0U) {
    block_dim = 1U;
  }
  uint64_t task_count = 1U;
  if (mode_key == kReduceLogSumExpModeAllReduce) {
    task_count = (total_numel == 0U) ? 1U : total_numel;
  } else {
    task_count = (output_count == 0U) ? 1U : output_count;
  }
  if (task_count < static_cast<uint64_t>(block_dim)) {
    block_dim = static_cast<uint32_t>(task_count);
  }
  if (mode_key == kReduceLogSumExpModeAllReduce) {
    block_dim = 1U;
  } else if (mode_key == kReduceLogSumExpModeGeneric) {
    block_dim = 1U;
  } else if (mode_key == kReduceLogSumExpModeConsecutive && inner_size > 1U && reduce_count > 1U &&
             output_count <= 512U) {
    // 小输出 inner-axis 归约不值得分核，单核更稳，且不会影响性能 case。
    block_dim = 1U;
  } else if (mode_key == kReduceLogSumExpModeConsecutive && inner_size > 1U &&
             outer_size < static_cast<uint64_t>(block_dim)) {
    // 910B3 上 inner-axis 小外维场景按奇数 block_dim 分核时，容易出现逻辑 block 空洞。
    // 这类 case 规模很小，收敛到不超过 outer_size 的 2 次幂更稳，不会成为性能短板。
    block_dim = FloorPow2U32(outer_size == 0U ? 1U : outer_size);
  }
  if (reduce_count == 1U && block_dim > 8U) {
    block_dim = 8U;
  }
  if (block_dim == 0U) {
    block_dim = 1U;
  }

  ReduceLogSumExpTilingData tiling;
  tiling.set_mode_key(mode_key);
  tiling.set_dtype_code(GetDtypeCode(x_desc->GetDataType()));
  tiling.set_keep_dims(keep_dims ? 1U : 0U);
  tiling.set_rank(static_cast<uint32_t>(rank));
  tiling.set_block_dim(block_dim);
  tiling.set_reserved0(0U);
  tiling.set_reduced_mask(reduced_mask);
  tiling.set_total_numel(total_numel);
  tiling.set_output_count(output_count);
  tiling.set_reduce_count(reduce_count);
  tiling.set_outer_size(outer_size);
  tiling.set_inner_size(inner_size);
  tiling.set_input_dims(dims.data());
  tiling.set_input_strides(strides.data());

  context->SetBlockDim(block_dim);
  context->SetTilingKey(0U);
  SaveTiling(context, tiling);

  size_t *workspace_sizes = context->GetWorkspaceSizes(1);
  if (workspace_sizes == nullptr) {
    return ge::GRAPH_FAILED;
  }
  size_t workspace_size = 0U;
  if (block_dim > 1U) {
    if (mode_key == kReduceLogSumExpModeAllReduce) {
      workspace_size = static_cast<size_t>(block_dim + 1U) * 32U;
    } else if (mode_key == kReduceLogSumExpModeConsecutive && inner_size > 1U) {
      const uint64_t dtype_bytes = static_cast<uint64_t>(GetDtypeBytes(x_desc->GetDataType()));
      const uint64_t align_elems = 32U / dtype_bytes;
      const uint64_t outputs_per_core =
          (output_count == 0U) ? 1U : ((output_count + static_cast<uint64_t>(block_dim) - 1U) / static_cast<uint64_t>(block_dim));
      const uint64_t stage_chunk_elems = AlignUpU64(outputs_per_core, align_elems);
      workspace_size = static_cast<size_t>(stage_chunk_elems * static_cast<uint64_t>(block_dim) * dtype_bytes);
    }
  }
  workspace_sizes[0] = workspace_size;
  return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
namespace {
bool NormalizeAxesForInfer(const gert::Tensor *axes_tensor, int64_t rank, std::vector<int64_t> &normalized_axes)
{
  return optiling::GetNormalizedAxes(axes_tensor, rank, normalized_axes);
}
}  // namespace

static ge::graphStatus InferShape(gert::InferShapeContext *context)
{
  if (context == nullptr) {
    return GRAPH_FAILED;
  }

  const gert::Shape *x_shape = context->GetInputShape(0);
  const gert::Tensor *axes_tensor = context->GetInputTensor(1);
  gert::Shape *y_shape = context->GetOutputShape(0);
  if (x_shape == nullptr || axes_tensor == nullptr || y_shape == nullptr) {
    return GRAPH_FAILED;
  }

  const int64_t rank = static_cast<int64_t>(x_shape->GetDimNum());
  if (rank < 0 || rank > static_cast<int64_t>(optiling::kReduceLogSumExpMaxRank)) {
    return GRAPH_PARAM_INVALID;
  }

  std::vector<int64_t> normalized_axes;
  if (!NormalizeAxesForInfer(axes_tensor, rank, normalized_axes)) {
    return GRAPH_PARAM_INVALID;
  }

  const bool keep_dims = optiling::GetKeepDimsAttr(context->GetAttrs());
  if (keep_dims) {
    y_shape->SetDimNum(static_cast<size_t>(rank));
    std::vector<uint8_t> reduced(static_cast<size_t>(rank), 0U);
    for (const int64_t axis : normalized_axes) {
      reduced[static_cast<size_t>(axis)] = 1U;
    }
    for (int64_t axis = 0; axis < rank; ++axis) {
      y_shape->SetDim(static_cast<size_t>(axis),
                      reduced[static_cast<size_t>(axis)] != 0U ? 1
                                                               : x_shape->GetDim(static_cast<size_t>(axis)));
    }
    if (rank == 0) {
      y_shape->SetScalar();
    }
    return GRAPH_SUCCESS;
  }

  if (normalized_axes.size() == static_cast<size_t>(rank)) {
    y_shape->SetScalar();
    return GRAPH_SUCCESS;
  }

  y_shape->SetDimNum(0U);
  for (int64_t axis = 0; axis < rank; ++axis) {
    if (!std::binary_search(normalized_axes.begin(), normalized_axes.end(), axis)) {
      y_shape->AppendDim(x_shape->GetDim(static_cast<size_t>(axis)));
    }
  }
  return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
  const auto input_data_type = context->GetInputDataType(0);
  context->SetOutputDataType(0, input_data_type);
  return ge::GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class ReduceLogSumExp : public OpDef {
public:
  explicit ReduceLogSumExp(const char *name) : OpDef(name)
  {
    this->Input("x")
        .ParamType(REQUIRED)
        .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_BF16, ge::DT_BF16})
        .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                             ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
    this->Input("axes")
        .ParamType(REQUIRED)
        .DataType({ge::DT_INT32, ge::DT_INT64, ge::DT_INT32,
                   ge::DT_INT64, ge::DT_INT32, ge::DT_INT64})
        .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                 ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                             ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
        .ValueDepend(OPTIONAL);
    this->Output("y")
        .ParamType(REQUIRED)
        .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_BF16, ge::DT_BF16})
        .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
        .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                             ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
    this->Attr("keep_dims").AttrType(OPTIONAL).Bool(false);

    this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
    OpAICoreConfig aicore_config;
    aicore_config.DynamicCompileStaticFlag(true)
        .DynamicRankSupportFlag(true)
        .DynamicShapeSupportFlag(true)
        .ExtendCfgInfo("aclnnSupport.value", "support_aclnn");
    this->AICore().SetTiling(optiling::TilingFunc);
    this->AICore().AddConfig("ascend910b", aicore_config);
  }
};

OP_ADD(ReduceLogSumExp);
}  // namespace ops
