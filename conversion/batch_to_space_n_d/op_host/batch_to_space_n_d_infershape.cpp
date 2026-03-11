/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "runtime_util.h"
#include "op_util.h"
#include "op_log.h"
#include "op_const.h"

using namespace ge;
namespace ops {
static const size_t BTS_IN_X_IDX = 0;
static const size_t BTS_IN_BLOCK_IDX = 1;
static const size_t BTS_IN_CROPS_IDX = 2;
static const size_t BTS_OUT_Y_IDX = 0;
static const size_t INDEX_0 = 0;
static const size_t INDEX_1 = 1;
static const size_t INDEX_2 = 2;

class BatchToSpaceNDInferShapeHelper {
public:
    explicit BatchToSpaceNDInferShapeHelper(gert::InferShapeContext* context)
    {
        context_ = context;
        x_shape_ = nullptr;
        y_shape_ = nullptr;
    }

    ge::graphStatus Inference();

private:
    ge::graphStatus Init();

private:
    gert::InferShapeContext* context_;
    const gert::Shape* x_shape_;
    gert::Shape* y_shape_;
    size_t block_num_;
    gert::Shape block_vec_;
    gert::Shape crops_vec_;
    bool is_const_block_;
    bool is_const_crops_;
};

ge::graphStatus BatchToSpaceNDInferShapeHelper::Init()
{
    if (context_ == nullptr) {
        OP_LOGE("BatchToSpaceNDInferShapeHelper", "context_ is invalid");
        return ge::GRAPH_FAILED;
    }

    x_shape_ = context_->GetInputShape(BTS_IN_X_IDX);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, x_shape_);

    const gert::Tensor* block_tensor = context_->GetInputTensor(BTS_IN_BLOCK_IDX);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, block_tensor);
    block_num_ = block_tensor->GetShapeSize();

    const gert::Tensor* crops_tensor = context_->GetInputTensor(BTS_IN_CROPS_IDX);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, crops_tensor);

    y_shape_ = context_->GetOutputShape(BTS_OUT_Y_IDX);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, y_shape_);

    is_const_block_ = false;
    is_const_crops_ = false;
    if (IsConstTensor(block_tensor)) {
        is_const_block_ = true;
        OP_CHECK(
            !ops::GetConstIntToShape<gert::InferShapeContext>(context_, BTS_IN_BLOCK_IDX, block_vec_),
            VECTOR_INFER_SHAPE_INNER_ERR_REPORT(context_->GetNodeName(), "get const block_shape data failed!"),
            return ge::GRAPH_FAILED);
    }

    if (IsConstTensor(crops_tensor)) {
        is_const_crops_ = true;
        OP_CHECK(
            !ops::GetConstIntToShape<gert::InferShapeContext>(context_, BTS_IN_CROPS_IDX, crops_vec_),
            VECTOR_INFER_SHAPE_INNER_ERR_REPORT(context_->GetNodeName(), "get const crops data failed!"),
            return ge::GRAPH_FAILED);
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus BatchToSpaceNDInferShapeHelper::Inference()
{
    if (Init() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    if (IsUnknownRank(x_shape_) || !is_const_block_) {
        return SetUnknownRank(y_shape_);
    }

    y_shape_->SetDimNum(0);
    int64_t first_dim = x_shape_->GetDim(INDEX_0);
    if (first_dim != UNKNOWN_DIM_VALUE_) {
        for (size_t i = 0; i < block_num_; i++) {
            OP_CHECK(
                block_vec_.GetDim(i) == 0,
                VECTOR_INFER_SHAPE_INNER_ERR_REPORT(
                    context_->GetNodeName(),
                    ConcatString(
                        "block_value has 0 data which is not supported, but get", ops::ToString(block_vec_).c_str())),
                return ge::GRAPH_FAILED);
            first_dim = first_dim / block_vec_.GetDim(i);
        }
    }
    y_shape_->AppendDim(first_dim);

    for (size_t i = 1; i <= block_num_; i++) {
        if (x_shape_->GetDim(i) != UNKNOWN_DIM_VALUE_ && is_const_crops_) {
            y_shape_->AppendDim(
                x_shape_->GetDim(i) * block_vec_.GetDim(i - INDEX_1) - crops_vec_.GetDim(INDEX_2 * i - INDEX_2) -
                crops_vec_.GetDim(INDEX_2 * i - INDEX_1));
        } else {
            y_shape_->AppendDim(UNKNOWN_DIM_VALUE_);
        }
    }

    for (size_t i = block_num_ + 1; i < x_shape_->GetDimNum(); i++) {
        y_shape_->AppendDim(x_shape_->GetDim(i));
    }

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus Infershape4BatchToSpaceND(gert::InferShapeContext* context)
{
    BatchToSpaceNDInferShapeHelper helper(context);
    return helper.Inference();
}

IMPL_OP_INFERSHAPE(BatchToSpaceND)
    .InferShape(Infershape4BatchToSpaceND)
    .InputsDataDependency({BTS_IN_BLOCK_IDX, BTS_IN_CROPS_IDX});
} // namespace ops
