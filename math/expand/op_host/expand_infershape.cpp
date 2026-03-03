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
#include "util/shape_util.h"

using namespace ge;
namespace ops {
template <typename T>
static bool ExpandCalDim(const gert::Tensor *shape_tensor, std::vector<int64_t> &vec_dim, std::vector<int64_t> &x_dims,
    int64_t &len_shape)
{
    const T *shape_val = shape_tensor->GetData<T>();
    int64_t len_x = x_dims.size();
    int64_t diff = abs(len_x - len_shape);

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
    const char *op_name = "Expand";
    auto x_shape = context->GetInputShape(0);
    auto output_shape = context->GetOutputShape(0);
    
    std::vector<int64_t> x_dims;
    int64_t len_x = (int64_t)x_shape->GetDimNum();
    for (int64_t i = 0; i < len_x; i++) {
        x_dims.push_back(x_shape->GetDim(i));
    }
    auto shape_shape = context->GetInputShape(1);

    auto shape_tensor = context->GetInputTensor(1);
    int64_t len_shape = shape_tensor->GetShapeSize();
    DataType data_type = shape_tensor->GetDataType();
    std::vector<int64_t> vec_dim;

    std::string res = "Expand: x is ";
    res += Ops::Base::ToString(*x_shape);
    res += ", and shape is ";
    res += Ops::Base::ToString(*shape_shape);
    res += " !";
    OP_LOGI(context->GetNodeName(), "%s", res.c_str());



    if (data_type == DT_INT32) {
        if (!ExpandCalDim<int32_t>(shape_tensor, vec_dim, x_dims, len_shape)) {
            OP_LOGE(op_name, "Data shape are not compatible!");
            return GRAPH_FAILED;
        }
    } else if (data_type == DT_INT64) {
        if (!ExpandCalDim<int64_t>(shape_tensor, vec_dim, x_dims, len_shape)) {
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

    std::string outStr = "Expand: y is ";
    outStr += Ops::Base::ToString(*output_shape);
    outStr += " !";
    OP_LOGI(context->GetNodeName(), "%s", outStr.c_str());

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(Expand).InputsDataDependency({ 1 }).InferShape(ExpandInferShapeFunc);
} // namespace ops
