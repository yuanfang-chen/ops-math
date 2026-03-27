/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <torch/extension.h>

#include "../common/pytorch_npu_helper.hpp"

#include <algorithm>
#include <dlfcn.h>
#include <string>
#include <vector>

using namespace at;

namespace {
std::vector<int64_t> CopyAxesToVector(const at::Tensor &axes_host)
{
  TORCH_CHECK(axes_host.device().type() == c10::DeviceType::CPU, "axes_host 必须位于 CPU");
  at::Tensor axes_flat = axes_host.reshape({-1});
  std::vector<int64_t> axes_vec;
  axes_vec.reserve(static_cast<size_t>(axes_flat.numel()));

  if (axes_flat.scalar_type() == at::kInt) {
    const auto *data = axes_flat.data_ptr<int32_t>();
    for (int64_t i = 0; i < axes_flat.numel(); ++i) {
      axes_vec.push_back(static_cast<int64_t>(data[i]));
    }
    return axes_vec;
  }
  if (axes_flat.scalar_type() == at::kLong) {
    const auto *data = axes_flat.data_ptr<int64_t>();
    for (int64_t i = 0; i < axes_flat.numel(); ++i) {
      axes_vec.push_back(data[i]);
    }
    return axes_vec;
  }

  TORCH_CHECK(false, "axes 仅支持 int32/int64");
  return axes_vec;
}

std::vector<int64_t> NormalizeAxes(const std::vector<int64_t> &axes, int64_t rank)
{
  TORCH_CHECK(rank >= 0, "rank 不能为负数");
  if (rank == 0) {
    TORCH_CHECK(axes.empty(), "标量输入仅允许空 axes");
    return {};
  }

  if (axes.empty()) {
    std::vector<int64_t> all_axes(static_cast<size_t>(rank));
    for (int64_t axis = 0; axis < rank; ++axis) {
      all_axes[static_cast<size_t>(axis)] = axis;
    }
    return all_axes;
  }

  std::vector<int64_t> normalized;
  std::vector<uint8_t> seen(static_cast<size_t>(rank), 0U);
  normalized.reserve(axes.size());
  for (int64_t axis : axes) {
    if (axis < 0) {
      axis += rank;
    }
    TORCH_CHECK(axis >= 0 && axis < rank, "axes 存在越界维度: ", axis);
    if (seen[static_cast<size_t>(axis)] != 0U) {
      continue;
    }
    seen[static_cast<size_t>(axis)] = 1U;
    normalized.push_back(axis);
  }
  std::sort(normalized.begin(), normalized.end());
  return normalized;
}

std::vector<int64_t> InferOutputShape(const at::Tensor &input, const std::vector<int64_t> &normalized_axes, bool keep_dims)
{
  const auto sizes = input.sizes();
  if (keep_dims) {
    std::vector<int64_t> out_shape(sizes.begin(), sizes.end());
    for (int64_t axis : normalized_axes) {
      out_shape[static_cast<size_t>(axis)] = 1;
    }
    return out_shape;
  }

  if (normalized_axes.size() == static_cast<size_t>(input.dim())) {
    return {};
  }

  std::vector<int64_t> out_shape;
  out_shape.reserve(static_cast<size_t>(std::max<int64_t>(input.dim(), 1)));
  for (int64_t axis = 0; axis < input.dim(); ++axis) {
    if (!std::binary_search(normalized_axes.begin(), normalized_axes.end(), axis)) {
      out_shape.push_back(sizes[static_cast<size_t>(axis)]);
    }
  }
  return out_shape;
}

at::Tensor EnsureNDTensor(const at::Tensor &tensor)
{
  if (tensor.device().type() != c10::DeviceType::PrivateUse1) {
    return tensor;
  }
  if (at_npu::native::get_npu_format(tensor) == ACL_FORMAT_ND) {
    return tensor;
  }
  return at_npu::native::npu_format_cast(tensor, ACL_FORMAT_ND);
}

std::string ResolveLogSumExpOpApiLibrary()
{
  void *func = GetOpApiFuncAddr("aclnnLogSumExp");
  TORCH_CHECK(func != nullptr, "无法解析 aclnnLogSumExp 符号，请检查自定义算子运行环境");

  Dl_info info {};
  if (dladdr(func, &info) == 0 || info.dli_fname == nullptr) {
    return {};
  }
  return std::string(info.dli_fname);
}
}  // namespace

at::Tensor reduce_log_sum_exp_npu(const at::Tensor &input, const at::Tensor &axes, bool keep_dims = false)
{
  TORCH_CHECK(input.device().type() == c10::DeviceType::PrivateUse1, "input 必须是 NPU Tensor");
  TORCH_CHECK(input.scalar_type() == at::kHalf || input.scalar_type() == at::kFloat || input.scalar_type() == at::kBFloat16,
              "input 仅支持 float16/float32/bfloat16");
  TORCH_CHECK(axes.defined(), "axes 不能为空");
  TORCH_CHECK(axes.scalar_type() == at::kInt || axes.scalar_type() == at::kLong, "axes 仅支持 int32/int64");

  at::Tensor axes_contiguous = axes.is_contiguous() ? axes : axes.contiguous();
  at::Tensor axes_host =
      axes_contiguous.device().type() == c10::DeviceType::CPU ? axes_contiguous : axes_contiguous.cpu();

  const auto normalized_axes = NormalizeAxes(CopyAxesToVector(axes_host), input.dim());
  if (input.dim() == 0) {
    return input.clone();
  }

  at::IntArrayRef axes_ref(normalized_axes);
  at::Tensor input_nd = EnsureNDTensor(input);
  at::Tensor input_contiguous = input_nd.is_contiguous() ? input_nd : input_nd.contiguous();
  const auto out_shape = InferOutputShape(input_contiguous, normalized_axes, keep_dims);
  at::Tensor result = at_npu::native::empty_with_format(out_shape, input_contiguous.options(), ACL_FORMAT_ND);
  EXEC_NPU_CMD(aclnnLogSumExp, input_contiguous, axes_ref, keep_dims, result);
  return result;
}

TORCH_LIBRARY(reduce_log_sum_exp_ops, m)
{
  m.def("reduce_log_sum_exp(Tensor input, Tensor axes, bool keep_dims=False) -> Tensor");
}

TORCH_LIBRARY_IMPL(reduce_log_sum_exp_ops, PrivateUse1, m)
{
  m.impl("reduce_log_sum_exp", &reduce_log_sum_exp_npu);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
  m.def("custom_op", &reduce_log_sum_exp_npu, "ReduceLogSumExp (NPU)");
  m.def("resolve_logsumexp_opapi_library", &ResolveLogSumExpOpApiLibrary, "Resolve aclnnLogSumExp provider");
}
