/**
 * ReduceStdWithMean 测试侧 PyTorch NPU 包装。
 * 说明：
 * 1. 直接对接自动生成的 aclnnReduceStdWithMeanCustom 两段式接口。
 * 2. 只做最小且必要的参数校验，保持与真实算子调用链一致。
 * 3. 当前脚手架阶段不在包装层引入任何额外数学逻辑。
 */
#include <algorithm>
#include <vector>

#include <pybind11/stl.h>
#include <torch/extension.h>

#include "../common/pytorch_npu_helper.hpp"

namespace py = pybind11;
using namespace at;

namespace {

std::vector<int64_t> CanonicalizeDims(const std::vector<int64_t> &dims, const int64_t rank)
{
    std::vector<int64_t> canonical;
    if (dims.empty()) {
        canonical.resize(rank);
        for (int64_t i = 0; i < rank; ++i) {
            canonical[static_cast<size_t>(i)] = i;
        }
        return canonical;
    }

    canonical.reserve(dims.size());
    for (auto dim : dims) {
        TORCH_CHECK(rank > 0, "标量输入不支持显式 dim");
        TORCH_CHECK(dim >= -rank && dim < rank, "dim 越界: ", dim, ", rank=", rank);
        if (dim < 0) {
            dim += rank;
        }
        canonical.push_back(dim);
    }
    std::sort(canonical.begin(), canonical.end());
    canonical.erase(std::unique(canonical.begin(), canonical.end()), canonical.end());
    return canonical;
}

std::vector<int64_t> InferOutputShape(const at::Tensor &x, const std::vector<int64_t> &dims, bool keepdim)
{
    if (keepdim) {
        std::vector<int64_t> out_shape(x.sizes().begin(), x.sizes().end());
        for (auto dim : dims) {
            out_shape[static_cast<size_t>(dim)] = 1;
        }
        return out_shape;
    }

    std::vector<int64_t> out_shape;
    out_shape.reserve(static_cast<size_t>(x.dim()));
    size_t dim_idx = 0;
    for (int64_t i = 0; i < x.dim(); ++i) {
        if (dim_idx < dims.size() && dims[dim_idx] == i) {
            ++dim_idx;
            continue;
        }
        out_shape.push_back(x.size(i));
    }
    return out_shape;
}

void CheckInput(const at::Tensor &x, const at::Tensor &mean)
{
    TORCH_CHECK(x.device().type() == c10::DeviceType::PrivateUse1, "x 必须是 NPU Tensor");
    TORCH_CHECK(mean.device().type() == c10::DeviceType::PrivateUse1, "mean 必须是 NPU Tensor");
    TORCH_CHECK(x.scalar_type() == at::kHalf || x.scalar_type() == at::kFloat || x.scalar_type() == at::kBFloat16,
                "x dtype 仅支持 float16/float32/bfloat16");
    TORCH_CHECK(mean.scalar_type() == x.scalar_type(), "mean dtype 必须与 x 一致");
    TORCH_CHECK(x.sizes() == mean.sizes(), "当前测试脚手架阶段仅支持 mean 与 x 同 shape，不支持广播");
    TORCH_CHECK(x.is_contiguous(), "x 必须是连续 Tensor");
    TORCH_CHECK(mean.is_contiguous(), "mean 必须是连续 Tensor");
}

}  // namespace

at::Tensor reduce_std_with_mean_npu(const at::Tensor &x,
                                    const at::Tensor &mean,
                                    const std::vector<int64_t> &dim = {},
                                    bool unbiased = true,
                                    bool keepdim = false,
                                    bool invert = false,
                                    double epsilon = 0.001,
                                    int64_t correction = 1)
{
    CheckInput(x, mean);

    const auto dims = CanonicalizeDims(dim, x.dim());
    const auto out_shape = InferOutputShape(x, dims, keepdim);
    at::Tensor out = at::empty(out_shape, x.options());

    at::IntArrayRef dim_ref(dims);
    EXEC_NPU_CMD(aclnnReduceStdWithMeanCustom, x, mean, dim_ref, unbiased, keepdim, invert, epsilon, correction, out);
    return out;
}

TORCH_LIBRARY(reduce_std_with_mean_ops, m)
{
    m.def("reduce_std_with_mean(Tensor x, Tensor mean, int[] dim, bool unbiased, bool keepdim, bool invert, float epsilon, int correction) -> Tensor");
}

TORCH_LIBRARY_IMPL(reduce_std_with_mean_ops, PrivateUse1, m)
{
    m.impl("reduce_std_with_mean", &reduce_std_with_mean_npu);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("custom_op",
          &reduce_std_with_mean_npu,
          py::arg("x"),
          py::arg("mean"),
          py::arg("dim") = std::vector<int64_t>{},
          py::arg("unbiased") = true,
          py::arg("keepdim") = false,
          py::arg("invert") = false,
          py::arg("epsilon") = 0.001,
          py::arg("correction") = 1,
          "ReduceStdWithMean (NPU)");
}
