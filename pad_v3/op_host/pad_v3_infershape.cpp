/**
 * @file pad_v3_infershape.cpp
 * @brief PadV3 算子 InferShape 实现
 *
 * 本文件实现了 PadV3 算子的 InferShape 函数，用于推导输出 tensor 的 shape 和 dtype。
 */

#include "graph/ge_tensor.h"
#include "graph/ascend_string.h"
#include "graph/operator.h"
#include "register/op_impl_registry.h"
#include "error_util.h"

using namespace ge;
using namespace gert;

namespace ops {
namespace math {
namespace conversion {
namespace pad_v3 {

namespace {
/**
 * @brief 将 paddings 数据从 contiguous 格式转换为标准格式
 *
 * @param paddings_data 原始 paddings 数据
 * @param dim_num 维度数
 * @param paddings_contiguous 是否为 contiguous 格式
 * @param left_pads 输出的左 padding 数组
 * @param right_pads 输出的右 padding 数组
 * @return 成功返回 ge::GRAPH_SUCCESS，失败返回 ge::GRAPH_FAILED
 */
ge::graphStatus ConvertPaddingsFormat(const int64_t* paddings_data, size_t dim_num, bool paddings_contiguous,
                                       std::vector<int64_t>& left_pads, std::vector<int64_t>& right_pads) {
    left_pads.resize(dim_num);
    right_pads.resize(dim_num);

    if (paddings_contiguous) {
        // contiguous 格式: [[left0, right0], [left1, right1], ...]
        for (size_t i = 0; i < dim_num; ++i) {
            left_pads[i] = paddings_data[2 * i];
            right_pads[i] = paddings_data[2 * i + 1];
        }
    } else {
        // non-contiguous 格式: [[left0, left1, ...], [right0, right1, ...]]
        for (size_t i = 0; i < dim_num; ++i) {
            left_pads[i] = paddings_data[i];
            right_pads[i] = paddings_data[dim_num + i];
        }
    }

    return ge::GRAPH_SUCCESS;
}

/**
 * @brief 计算 padding 后的 shape
 *
 * @param in_shape 输入 shape
 * @param left_pads 左 padding
 * @param right_pads 右 padding
 * @param out_shape 输出 shape
 * @return 成功返回 ge::GRAPH_SUCCESS，失败返回 ge::GRAPH_FAILED
 */
ge::graphStatus ComputeOutputShape(const std::vector<int64_t>& in_shape,
                                    const std::vector<int64_t>& left_pads,
                                    const std::vector<int64_t>& right_pads,
                                    std::vector<int64_t>& out_shape) {
    size_t dim_num = in_shape.size();
    out_shape.resize(dim_num);

    for (size_t i = 0; i < dim_num; ++i) {
        out_shape[i] = in_shape[i] + left_pads[i] + right_pads[i];
        // 检查 padding 后维度是否为负数
        if (out_shape[i] < 0) {
            return ge::GRAPH_FAILED;
        }
    }

    return ge::GRAPH_SUCCESS;
}
}  // namespace

/**
 * @brief PadV3 InferShape 函数
 *
 * @param op 算子对象
 * @param tensor_input 输入 tensor 信息
 * @param tensor_output 输出 tensor 信息
 * @return 成功返回 ge::GRAPH_SUCCESS，失败返回 ge::GRAPH_FAILED
 */
ge::graphStatus InferShapeForPadV3(gert::InferShapeContext* context) {
    // 获取输入 x 的 shape
    const gert::StorageShape* x_shape = context->GetInputShape(0);
    if (x_shape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    // 获取 paddings 输入
    const gert::Tensor* paddings_tensor = context->GetInputTensor(1);
    if (paddings_tensor == nullptr) {
        return ge::GRAPH_FAILED;
    }

    // 获取属性
    auto attrs = context->GetAttrs();
    if (attrs == nullptr) {
        return ge::GRAPH_FAILED;
    }

    // 获取 mode 属性（默认为 "constant"）
    const char* mode = attrs->GetAttrPointer<char>(0);
    if (mode == nullptr) {
        mode = "constant";
    }

    // 获取 paddings_contiguous 属性（默认为 true）
    const bool* paddings_contiguous_ptr = attrs->GetAttrPointer<bool>(1);
    bool paddings_contiguous = (paddings_contiguous_ptr == nullptr) ? true : *paddings_contiguous_ptr;

    // 获取输入 x 的维度数
    size_t dim_num = x_shape->GetStorageShape().GetDimNum();
    if (dim_num > 8) {
        // 超过最大维度数
        return ge::GRAPH_FAILED;
    }

    // 获取 paddings 数据
    const int64_t* paddings_data = paddings_tensor->GetData<int64_t>();
    if (paddings_data == nullptr) {
        return ge::GRAPH_FAILED;
    }

    // 检查 paddings 个数是否为输入 shape 维度的 2 倍
    size_t paddings_num = paddings_tensor->GetShapeSize();
    if (paddings_num != 2 * dim_num) {
        return ge::GRAPH_FAILED;
    }

    // 转换 paddings 格式
    std::vector<int64_t> left_pads;
    std::vector<int64_t> right_pads;
    if (ConvertPaddingsFormat(paddings_data, dim_num, paddings_contiguous, left_pads, right_pads) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    // 获取输入 shape
    std::vector<int64_t> in_shape(dim_num);
    for (size_t i = 0; i < dim_num; ++i) {
        in_shape[i] = x_shape->GetStorageShape().GetDim(i);
    }

    // 计算输出 shape
    std::vector<int64_t> out_shape;
    if (ComputeOutputShape(in_shape, left_pads, right_pads, out_shape) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    // 设置输出 shape
    gert::StorageShape* y_shape = context->GetOutputShape(0);
    if (y_shape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    std::vector<int64_t> out_dims(out_shape.begin(), out_shape.end());
    y_shape->SetStorageShape(gert::Shape(out_dims));

    return ge::GRAPH_SUCCESS;
}

/**
 * @brief PadV3 InferDataType 函数
 *
 * @param context InferDataType 上下文
 * @return 成功返回 ge::GRAPH_SUCCESS，失败返回 ge::GRAPH_FAILED
 */
ge::graphStatus InferDataTypeForPadV3(gert::InferDataTypeContext* context) {
    // 输出 y 的数据类型与输入 x 相同
    const ge::DataType x_dtype = context->GetInputDataType(0);
    context->SetOutputDataType(0, x_dtype);
    return ge::GRAPH_SUCCESS;
}

}  // namespace pad_v3
}  // namespace conversion
}  // namespace math
}  // namespace ops

// 注册 InferShape 函数
namespace gert {
impl::OpImplRegisterer<ops::math::conversion::pad_v3::InferShapeForPadV3>
    g_infer_shape_pad_v3("PadV3");
impl::OpImplRegisterer<ops::math::conversion::pad_v3::InferDataTypeForPadV3>
    g_infer_data_type_pad_v3("PadV3");
}  // namespace gert
