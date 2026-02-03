/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file strided_slice_v2.cc
 * \brief
 */
#include <numeric>
#include <cmath>
#include "../../strided_slice/op_host/op_api/strided_slice.h"
#include "../../../common/op_common/util/op_log.h"
#include "../../../common/inc/op_const.h"

namespace ops {
using namespace ge;

static const size_t IDX_X = 0;
static const size_t IDX_BEGIN = 1;
static const size_t IDX_END = 2;
static const size_t IDX_AXES = 3;
static const size_t IDX_STRIDES = 4;
static const size_t IDX_Y = 0;
static const size_t IDX_MASK_BEGIN = 0;
static const size_t IDX_MASK_END = 1;
static const size_t IDX_MASK_ELLIPSIS = 2;
static const size_t IDX_MASK_NEW_AXIS = 3;
static const size_t IDX_MASK_SHRINK_AXIS = 4;

static bool GetValueList(QuickVector& valueList) {
    return (valueList.GetDimNum() != 0);
}

static int64_t CalcMaxShapeSize(int64_t begin_shape_size, int64_t end_shape_size) {
    int64_t shape_max = static_cast<int64_t>(-1);

    shape_max = std::max(begin_shape_size, shape_max);
    shape_max = std::max(end_shape_size, shape_max);
    OP_LOGD(OP_NAME, "begin_shape_size:%ld, end_shape_size:%ld, shape_max:%ld.",
            begin_shape_size, end_shape_size, shape_max);
    return shape_max;
}

template <typename T>
static void PositiveAxisImpl(int32_t inputDims, const gert::Tensor* axesTensor, std::vector<int64_t>& newAxes) {
    int32_t axesSize = static_cast<int32_t>(axesTensor->GetShapeSize());
    const T* data = axesTensor->GetData<T>();
    if (data == nullptr) {
        OP_LOGE(OP_NAME, "Failed to get tensor data, data is null.");
        return;
    }
    for (int32_t i = 0; i < axesSize; i++) {
        int32_t value = static_cast<int32_t>(data[i]);
        if (value >= 0 && value < inputDims) {
        newAxes.push_back(value);
        } else if (value < 0 && value >= -inputDims) {
        newAxes.push_back(value + inputDims);
        }
    }
    return;
}

static std::vector<int64_t> ConstructValidAxis(const gert::Tensor* axesTensor, int32_t inputDims) {
    std::vector<int64_t> newAxes;
    if (!axesTensor || axesTensor->GetShapeSize() == 0) {
        newAxes.resize(inputDims);
        std::iota(newAxes.begin(), newAxes.end(), 0);
        return newAxes;
    }
    if (axesTensor->GetDataType() == ge::DT_INT32) {
        PositiveAxisImpl<int32_t>(inputDims, axesTensor, newAxes);
    } else {
        PositiveAxisImpl<int64_t>(inputDims, axesTensor, newAxes);
    }
    return newAxes;
}

static int64_t GetConstIndexValue(const gert::Tensor* tensor, int32_t idx) {
    // idx must be valid
    int64_t value = 0;
    if (tensor->GetDataType() == ge::DT_INT32) {
        const int32_t* data = tensor->GetData<int32_t>();
        if (data == nullptr) {
            OP_LOGE(OP_NAME, "Failed to get tensor data, data is null.");
            return 0;
        }
        value = static_cast<int64_t>(data[idx]);
    } else {
        const int64_t* data = tensor->GetData<int64_t>();
        if (data == nullptr) {
            OP_LOGE(OP_NAME, "Failed to get tensor data, data is null.");
            return 0;
        }
        value = data[idx];
    }
    OP_LOGD(OP_NAME.c_str(), "const tensor[%d] is %ld.", idx, value);
    return value;
}

static int64_t GetConstIndexValue(const gert::Tensor* tensor, int32_t idx, int64_t inputSize) {
    // idx must be valid
    int64_t value = 0;
    if (tensor->GetDataType() == ge::DT_INT32) {
        const int32_t* data = tensor->GetData<int32_t>();
        if (data == nullptr) {
            OP_LOGE(OP_NAME, "Failed to get tensor data, data is null.");
            return 0;
        }
        value = static_cast<int64_t>(data[idx]);
    } else {
        const int64_t* data = tensor->GetData<int64_t>();
        if (data == nullptr) {
            OP_LOGE(OP_NAME, "Failed to get tensor data, data is null.");
            return 0;
        }
        value = data[idx];
    }

    OP_LOGD(OP_NAME.c_str(), "const tensor[%d] is %ld.", idx, value);
    return value;
}

static void ConstructStrideList(const gert::Tensor* strideTensor, int32_t dimNum, const std::vector<int64_t>& axes,
                                QuickVector& list_strides)
{
    for (int32_t i = 0; i < dimNum; i++) {
        list_strides.AppendDim(1);
    }
    if (!strideTensor) {
        OP_LOGD(OP_NAME, "Stride tensor is null. Set stride as 1.");
        return;
    }

    // update list_strides with const value of strideTensor
    const int32_t strideSize = static_cast<int32_t>(strideTensor->GetShapeSize());
    const int32_t axesSize = static_cast<int32_t>(axes.size());
    for (int32_t i = 0; i < axesSize && i < strideSize; i++) {
        int64_t axesValue = axes[i];
        list_strides.SetDim(axesValue, GetConstIndexValue(strideTensor, i));
    }
    OP_LOGD(OP_NAME, "strideSize:%d, axesSize:%d.", strideSize, axesSize);
    return;
}

static void ConstructBeginList(const gert::Tensor* beginTensor, const gert::Shape* xShape,
                               const std::vector<int64_t>& axes, QuickVector& beginList) {
    // init beginList with 0
    const int32_t dimNum = static_cast<int32_t>(xShape->GetDimNum());
    for (int32_t i = 0; i < dimNum; i++) {
        beginList.AppendDim(0);
    }

    // update beginList with const value of beginTensor
    const int32_t beginsSize = static_cast<int32_t>(beginTensor->GetShapeSize());
    const int32_t axesSize = static_cast<int32_t>(axes.size());
    for (int32_t i = 0; i < axesSize && i < beginsSize; i++) {
        int64_t axesValue = axes[i];
        beginList.SetDim(axesValue, GetConstIndexValue(beginTensor, i, xShape->GetDim(axesValue)));
    }
    OP_LOGD(OP_NAME, "dimNum:%d, beginsSize:%d, axesSize:%d.", dimNum, beginsSize, axesSize);
    return;
}

static void ConstructEndList(const gert::Tensor* endTensor, const gert::Shape* xShape,
                             const std::vector<int64_t>& axes, QuickVector& endList) {
    // init endList with input_shape
    const int32_t dimNum = static_cast<int32_t>(xShape->GetDimNum());
    for (int32_t i = 0; i < dimNum; i++) {
        endList.AppendDim(xShape->GetDim(i));
    }

    // update endList with const value of endTensor
    const int32_t endSize = static_cast<int32_t>(endTensor->GetShapeSize());
    const int32_t axesSize = static_cast<int32_t>(axes.size());
    for (int32_t i = 0;  i < axesSize && i < endSize; i++) {
        int64_t axesValue = axes[i];
        endList.SetDim(axesValue, GetConstIndexValue(endTensor, i, xShape->GetDim(axesValue)));
    }
    OP_LOGD(OP_NAME, "dimNum:%d, endSize:%d, axesSize:%d.", dimNum, endSize, axesSize);
    return;
}

static ge::graphStatus InferShape4StridedSliceV2(gert::InferShapeContext* context) {
    StridedSliceParams input_params;

    const auto shape_x = context->GetInputShape(IDX_X);
    OPS_CHECK_NULL_WITH_CONTEXT(context, shape_x);
    auto shape_y = context->GetOutputShape(IDX_Y);
    OPS_CHECK_NULL_WITH_CONTEXT(context, shape_y);
    auto shape_begin = context->GetInputShape(IDX_BEGIN);
    OPS_CHECK_NULL_WITH_CONTEXT(context, shape_begin);
    auto shape_end = context->GetInputShape(IDX_END);
    OPS_CHECK_NULL_WITH_CONTEXT(context, shape_end);
    auto tensor_begin = context->GetInputTensor(IDX_BEGIN);
    OPS_CHECK_NULL_WITH_CONTEXT(context, tensor_begin);
    auto tensor_end = context->GetInputTensor(IDX_END);
    OPS_CHECK_NULL_WITH_CONTEXT(context, tensor_end);

    int32_t input_dim_num = static_cast<int32_t>(shape_x->GetDimNum());
    std::vector<int64_t> new_axis = ConstructValidAxis(context->GetOptionalInputTensor(IDX_AXES), input_dim_num);
    const gert::Tensor* tensor_strides = context->GetOptionalInputTensor(IDX_STRIDES);
    ConstructStrideList(tensor_strides, input_dim_num, new_axis, input_params.strides);

    OP_LOGI(context, "shape_x:%s, shape_y:%s, shape_begin:%s, shape_end:%s.",
        ToString(shape_x).c_str(), ToString(shape_y).c_str(), ToString(shape_begin).c_str(),
        ToString(shape_end).c_str());

    // calc max shape of (begin, end, strides)
    int64_t shape_max = CalcMaxShapeSize(shape_begin->GetDim(0), shape_end->GetDim(0));
    // necessary input valid check
    if (shape_max == static_cast<int64_t>(-1)) {
        OP_LOGD(OP_NAME, "max shape is -1.");
        shape_y->SetDimNum(0);
        shape_y->AppendDim(UNKNOWN_DIM_NUM);
        return GRAPH_SUCCESS;
    }

    ConstructBeginList(tensor_begin, shape_x, new_axis, input_params.begin);
    ConstructEndList(tensor_end, shape_x, new_axis, input_params.end);
    bool valid_begin = GetValueList(input_params.begin);
    bool valid_end = GetValueList(input_params.end);
    bool valid_strides = GetValueList(input_params.strides);

    OP_LOGD(OP_NAME, "begin_list:%s, valid_begin:%d.", ToString(input_params.begin).c_str(), valid_begin);
    OP_LOGD(OP_NAME, "end_list:%s, valid_end:%d.", ToString(input_params.end).c_str(), valid_end);
    OP_LOGD(OP_NAME, "stride_list:%s, valid_strides:%d.", ToString(input_params.strides).c_str(), valid_strides);

    // check (begin, end) shape size same
    if (input_params.end.GetDimNum() != input_params.begin.GetDimNum()) {
        std::string err_msg = OtherErrMsg("end shape, begin shape length mismatch!");
        VECTOR_INFER_SHAPE_INNER_ERR_REPORT(OP_NAME, err_msg);
        return GRAPH_FAILED;
    }

    // Get relevant masks from const node
    auto attrs = context->GetAttrs();
    OPS_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const int64_t* mask_begin = attrs->GetAttrPointer<int64_t>(IDX_MASK_BEGIN);
    OPS_CHECK_NULL_WITH_CONTEXT(context, mask_begin);
    const int64_t* mask_end = attrs->GetAttrPointer<int64_t>(IDX_MASK_END);
    OPS_CHECK_NULL_WITH_CONTEXT(context, mask_end);
    const int64_t* mask_ellipsis = attrs->GetAttrPointer<int64_t>(IDX_MASK_ELLIPSIS);
    OPS_CHECK_NULL_WITH_CONTEXT(context, mask_ellipsis);
    const int64_t* mask_new_axis = attrs->GetAttrPointer<int64_t>(IDX_MASK_NEW_AXIS);
    OPS_CHECK_NULL_WITH_CONTEXT(context, mask_new_axis);
    const int64_t* mask_shrink_axis = attrs->GetAttrPointer<int64_t>(IDX_MASK_SHRINK_AXIS);
    OPS_CHECK_NULL_WITH_CONTEXT(context, mask_shrink_axis);

    // infer shape
    input_params.input_shape = *shape_x;
    input_params.begin_mask = static_cast<uint64_t>(*mask_begin);
    input_params.end_mask = static_cast<uint64_t>(*mask_end);
    input_params.ellipsis_mask = static_cast<uint64_t>(*mask_ellipsis);
    input_params.new_axis_mask = static_cast<uint64_t>(*mask_new_axis);
    input_params.shrink_axis_mask = static_cast<uint64_t>(*mask_shrink_axis);
    input_params.begin_valid = valid_begin;
    input_params.end_valid = valid_end;
    input_params.stride_valid = valid_strides;
    if (!InferShape(input_params, shape_y)) {
        OP_LOGE(OP_NAME, "StridedSliceV2 inferShape fail.");
        return GRAPH_FAILED;
    }

    OP_LOGD(context, "output_shape:%s", ToString(shape_y).c_str());
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(StridedSliceV2)
    .InferShape(InferShape4StridedSliceV2)
    .InputsDataDependency({IDX_BEGIN, IDX_END, IDX_AXES, IDX_STRIDES});
} // namespace ops