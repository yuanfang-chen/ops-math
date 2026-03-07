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
 * \file expand_infershape.cpp
 * \brief
 */
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "op_util.h"

using namespace ge;
namespace ops {
template <typename T>
static bool ExpandCalDim(const gert::Tensor *shape_tensor, std::vector<int64_t> &vec_dim, std::vector<int64_t> &x_dims,
    int64_t &len_shape, gert::InferShapeContext *context)
{
    const T *shape_val = shape_tensor->GetData<T>();
    int64_t len_x = x_dims.size();
    int64_t diff = abs(len_x - len_shape);

    std::string shapeStr = "Expand: shape_shape is [ ";

    for (size_t i = 0; i < (size_t)len_shape; i++) {
        shapeStr +=std::to_string(shape_val[i]);
        if (i < (size_t)len_shape - 1) {
            shapeStr += ", ";
        }
    }
    shapeStr += " ] !";
    OP_LOGI(context->GetNodeName(), "%s", shapeStr.c_str());

    if (len_shape < len_x) {
        for (int64_t i = 0; i < diff; i++) {
            vec_dim.push_back(x_dims[i]);
        }
        for (int64_t i = diff; i < len_x; i++) {
            T dim = shape_val[i - diff];
            if (dim == 0) {
                vec_dim.push_back(dim);
                continue;
            }
            if ((x_dims[i] != dim) && (x_dims[i] != 1) && (dim != 1)) {
                OP_LOGE("Expand", "x dims cannot expand to shape's dim, when x_dims[%ld] is %ld and shape_val[%ld] is %ld",
                            i, x_dims[i], i - diff, (int64_t)dim);
                return false;
            }
            if (x_dims[i] > dim) {
                vec_dim.push_back(x_dims[i]);
            } else {
                vec_dim.push_back(dim);
            }
        }
    } else {
        for (int64_t i = 0; i < diff; i++) {
            vec_dim.push_back(shape_val[i]);
        }
        for (int64_t i = diff; i < len_shape; i++) {
            T dim = shape_val[i];
            if (dim == 0) {
                vec_dim.push_back(dim);
                continue;
            }
            if ((x_dims[i - diff] != dim) && (x_dims[i - diff] != 1) && (dim != 1)) {
                OP_LOGE("Expand", "x dims cannot expand to shape's dim, when x_dims[%ld] is %ld and shape_val[%ld] is %ld",
                            i - diff, x_dims[i - diff], i, (int64_t)dim);
                return false;
            }
            if (x_dims[i - diff] > dim) {
                vec_dim.push_back(x_dims[i - diff]);
            } else {
                vec_dim.push_back(dim);
            }
        }
    }
    return true;
}

static ge::graphStatus ExpandInferShapeFunc(gert::InferShapeContext *context)
{
    OP_LOGD(context->GetNodeName(),"Enter Math AICore InferShape4Expand!");
    const char *op_name = "Expand";
    auto x_shape = context->GetInputShape(0);
    auto output_shape = context->GetOutputShape(0);
    
    std::vector<int64_t> x_dims;
    int64_t len_x = (int64_t)x_shape->GetDimNum();
    for (int64_t i = 0; i < len_x; i++) {
        x_dims.push_back(x_shape->GetDim(i));
    }
    
    std::string xStr = "Expand: x_shape is ";
    xStr += Ops::Base::ToString(*x_shape);
    xStr += " !";
    OP_LOGI(context->GetNodeName(), "%s", xStr.c_str());

    auto shape_tensor = context->GetInputTensor(1);
    int64_t len_shape = shape_tensor->GetShapeSize();
    DataType data_type = shape_tensor->GetDataType();
    std::vector<int64_t> vec_dim;

    if (data_type == DT_INT32) {
        if (!ExpandCalDim<int32_t>(shape_tensor, vec_dim, x_dims, len_shape, context)) {
            OP_LOGE(op_name, "Data shape are not compatible!");
            return GRAPH_FAILED;
        }
    } else if (data_type == DT_INT64) {
        if (!ExpandCalDim<int64_t>(shape_tensor, vec_dim, x_dims, len_shape, context)) {
            OP_LOGE(op_name, "Data shape are not compatible!");
            return GRAPH_FAILED;
        }
    } else {
        OP_LOGE(op_name, "Data type not supported!");
        return GRAPH_PARAM_INVALID;
    }

    int64_t len_res = vec_dim.size();
    output_shape->SetDimNum(len_res);
    for (int64_t i = 0; i < len_res; i++) {
        output_shape->SetDim(i, vec_dim[i]);
    }

    std::string res = "Expand: y_shape is ";
    res += Ops::Base::ToString(*output_shape);
    res += " !";
    OP_LOGI(context->GetNodeName(), "%s", res.c_str());

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(Expand).InputsDataDependency({ 1 }).InferShape(ExpandInferShapeFunc);

// #include "log/log.h"
// #include "register/op_impl_registry.h"
// #include "op_util.h"

// using namespace ge;
// using namespace Ops::Base;

// namespace ops {
// constexpr size_t INPUT_INDEX_SHAPE = 1;

// template <typename T>
// static void GetConstValueToShape(const gert::Tensor* tensor, size_t size, gert::Shape* shape)
// {
//     const T* value = tensor->GetData<T>();
//     shape->SetDimNum(size);
//     for (size_t i = 0; i < size; i++) {
//         shape->SetDim(i, value[i]);
//     }
// }

// static ge::graphStatus InferShape4Expand(gert::InferShapeContext* context)
// {
//     OP_LOGD(context->GetNodeName(),"Enter Math AICore InferShape4Expand!");
//     auto x_shape = context->GetInputShape(0);
//     OP_CHECK_NULL_WITH_CONTEXT(context, x_shape);
//     auto out_shape = context->GetOutputShape(0);
//     OP_CHECK_NULL_WITH_CONTEXT(context, out_shape);
//     auto shape_tensor = context->GetInputTensor(INPUT_INDEX_SHAPE);
//     auto shape_size = static_cast<size_t>(shape_tensor->GetShapeSize());
//     OP_CHECK_IF(
//         shape_size < x_shape->GetDimNum(),
//         OP_LOGE(context->GetNodeName(), "%s",
//             ConcatString("shape size ", shape_size, " cannot be less than x size ", x_shape->GetDimNum(), ", error!")
//                 .c_str()),
//         return ge::GRAPH_FAILED);
//     out_shape->SetDimNum(shape_size);
//     OP_LOGD(context->GetNodeName(), "shape_size is %zu", shape_size);
//     DataType data_type = shape_tensor->GetDataType();
//     OP_CHECK_IF(
//         (data_type != DT_INT32) && (data_type != DT_INT64),
//         OP_LOGE(context->GetNodeName(), "%s",
//             ConcatString("shape's dtype ", Ops::Base::ToString(data_type), " must be in (int32,int64)!").c_str()),
//         return ge::GRAPH_FAILED);
//     size_t diff = shape_size - x_shape->GetDimNum();
//     if (data_type == DT_INT32) {
//         GetConstValueToShape<int32_t>(shape_tensor, shape_size, out_shape);
//     } else {
//         GetConstValueToShape<int64_t>(shape_tensor, shape_size, out_shape);
//     }
//     for (size_t i = 0; i < shape_size; i++) {
//         if (out_shape->GetDim(i) == -1) {
//             if (i >= diff) {
//                 out_shape->SetDim(i, x_shape->GetDim(i - diff));
//             } else {
//                 out_shape->SetDim(i, 1);
//             }
//         }
//         if (i < diff) {
//             continue;
//         }
//         // OP_CHECK_IF(
//         //     (out_shape->GetDim(i) != x_shape->GetDim(i - diff)) && (1 != x_shape->GetDim(i - diff)),
//         //     OP_LOGE(context->GetNodeName(), "%s",
//         //             ConcatString(Ops::Base::ToString(*x_shape).c_str(), " can not expand ",
//         //             Ops::Base::ToString(*out_shape).c_str()).c_str()),
//         //     return ge::GRAPH_FAILED);
//     }
//     return GRAPH_SUCCESS;
// }

// IMPL_OP_INFERSHAPE(Expand).InferShape(InferShape4Expand).InputsDataDependency({INPUT_INDEX_SHAPE});
} // namespace ops
