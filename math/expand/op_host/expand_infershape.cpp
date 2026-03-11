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
using namespace Ops::Base;

namespace ops {
constexpr size_t INPUT_INDEX_SHAPE = 1;

template <typename T>
static void GetConstValueToShape(const gert::Tensor* tensor, size_t size, gert::Shape* shape, gert::InferShapeContext* context)
{
    const T* value = tensor->GetData<T>();
    shape->SetDimNum(size);

    std::string shapeStr = "Expand: shape_shape is [ ";

    for (size_t i = 0; i < size; i++) {
        shape->SetDim(i, value[i]);
        shapeStr +=std::to_string(value[i]);
        shapeStr += ", ";
    }
    shapeStr += " ] !";
    OP_LOGI(context->GetNodeName(), "%s", shapeStr.c_str());
}

static ge::graphStatus InferShape4Expand(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(),"Enter Math AICore InferShape4Expand!");
    auto x_shape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, x_shape);
    auto out_shape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, out_shape);
    auto shape_tensor = context->GetInputTensor(INPUT_INDEX_SHAPE);
    auto shape_size = static_cast<size_t>(shape_tensor->GetShapeSize());
    OP_CHECK_IF(
        shape_size < x_shape->GetDimNum(),
        OP_LOGE(context->GetNodeName(), "%s",
            ConcatString("shape size ", shape_size, " cannot be less than x size ", x_shape->GetDimNum(), ", error!")
                .c_str()),
        return ge::GRAPH_FAILED);
    out_shape->SetDimNum(shape_size);
    OP_LOGD(context->GetNodeName(), "shape_size is %zu", shape_size);
    DataType data_type = shape_tensor->GetDataType();
    OP_CHECK_IF(
        (data_type != DT_INT32) && (data_type != DT_INT64),
        OP_LOGE(context->GetNodeName(), "%s",
            ConcatString("shape's dtype ", Ops::Base::ToString(data_type), " must be in (int32,int64)!").c_str()),
        return ge::GRAPH_FAILED);
    size_t diff = shape_size - x_shape->GetDimNum();

    std::string xStr = "Expand: x_shape is ";
    xStr += Ops::Base::ToString(*x_shape);
    xStr += " !";
    OP_LOGI(context->GetNodeName(), "%s", xStr.c_str());



    if (data_type == DT_INT32) {
        GetConstValueToShape<int32_t>(shape_tensor, shape_size, out_shape, context);
    } else {
        GetConstValueToShape<int64_t>(shape_tensor, shape_size, out_shape, context);
    }
    for (size_t i = 0; i < shape_size; i++) {
        if (out_shape->GetDim(i) == -1) {
            if (i >= diff) {
                out_shape->SetDim(i, x_shape->GetDim(i - diff));
            } else {
                out_shape->SetDim(i, 1);
            }
        }
        if (i < diff) {
            continue;
        }

        // OP_CHECK_IF(
        //     (out_shape->GetDim(i) != x_shape->GetDim(i - diff)) && (1 != x_shape->GetDim(i - diff)),
        //     OP_LOGE(context->GetNodeName(), "%s",
        //             ConcatString(Ops::Base::ToString(*x_shape).c_str(), " can not expand ",
        //             Ops::Base::ToString(*out_shape).c_str()).c_str()),
        //     return ge::GRAPH_FAILED);
    }

    std::string res = "Expand: y_shape is ";
    res += Ops::Base::ToString(*out_shape);
    res += " !";
    OP_LOGI(context->GetNodeName(), "%s", res.c_str());

    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(Expand).InferShape(InferShape4Expand).InputsDataDependency({INPUT_INDEX_SHAPE});
} // namespace ops
