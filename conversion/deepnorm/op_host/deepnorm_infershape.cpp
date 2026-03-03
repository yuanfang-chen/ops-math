/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file deepnorm_infershape.cpp
 * \brief DeepNorm算子Shape推导
 */
#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {
static constexpr int64_t IDX_X = 0;
static constexpr int64_t IDX_GX = 1;
static constexpr int64_t IDX_GAMMA = 2;
static constexpr int64_t IDX_BETA = 3;
static constexpr int64_t IDX_MEAN = 0;
static constexpr int64_t IDX_RSTD = 1;
static constexpr int64_t IDX_Y = 2;

static ge::graphStatus InferShapeDeepnorm(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShapeDeepnorm");

    // 获取输入shape
    const gert::Shape* xShape = context->GetInputShape(IDX_X);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);

    const gert::Shape* gxShape = context->GetInputShape(IDX_GX);
    OP_CHECK_NULL_WITH_CONTEXT(context, gxShape);

    const gert::Shape* gammaShape = context->GetInputShape(IDX_GAMMA);
    OP_CHECK_NULL_WITH_CONTEXT(context, gammaShape);

    const gert::Shape* betaShape = context->GetInputShape(IDX_BETA);
    OP_CHECK_NULL_WITH_CONTEXT(context, betaShape);

    // 获取输出shape
    gert::Shape* meanShape = context->GetOutputShape(IDX_MEAN);
    OP_CHECK_NULL_WITH_CONTEXT(context, meanShape);

    gert::Shape* rstdShape = context->GetOutputShape(IDX_RSTD);
    OP_CHECK_NULL_WITH_CONTEXT(context, rstdShape);

    gert::Shape* yShape = context->GetOutputShape(IDX_Y);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);

    // Shape校验
    auto xDimNum = xShape->GetDimNum();
    auto gxDimNum = gxShape->GetDimNum();
    auto gammaDimNum = gammaShape->GetDimNum();
    auto betaDimNum = betaShape->GetDimNum();

    OP_CHECK_IF(
        xDimNum != gxDimNum,
        OP_LOGE(context, "DeepNorm: x and gx rank mismatch: %zu vs %zu", xDimNum, gxDimNum),
        return ge::GRAPH_FAILED);

    OP_CHECK_IF(
        gammaDimNum != betaDimNum,
        OP_LOGE(context, "DeepNorm: gamma and beta rank mismatch: %zu vs %zu", gammaDimNum, betaDimNum),
        return ge::GRAPH_FAILED);

    OP_CHECK_IF(
        xDimNum != gammaDimNum,
        OP_LOGE(context, "DeepNorm: x and gamma rank mismatch: %zu vs %zu", xDimNum, gammaDimNum),
        return ge::GRAPH_FAILED);

    // 设置输出shape
    // y.shape = x.shape
    yShape->SetDimNum(xDimNum);
    for (size_t i = 0; i < xDimNum; i++) {
        yShape->SetDim(i, xShape->GetDim(i));
    }

    // mean.shape = rstd.shape，归约维度置为1，不归约维度与x相同
    meanShape->SetDimNum(xDimNum);
    rstdShape->SetDimNum(xDimNum);
    for (size_t i = 0; i < xDimNum; i++) {
        if (gammaShape->GetDim(i) > 1) {
            // 归约维度
            meanShape->SetDim(i, 1);
            rstdShape->SetDim(i, 1);
        } else {
            // 不归约维度
            meanShape->SetDim(i, xShape->GetDim(i));
            rstdShape->SetDim(i, xShape->GetDim(i));
        }
    }

    // 推导输出dtype
    // y.dtype = x.dtype
    auto xDesc = context->GetInputDesc(IDX_X);
    OP_CHECK_NULL_WITH_CONTEXT(context, xDesc);
    auto yDesc = context->GetOutputDesc(IDX_Y);
    OP_CHECK_NULL_WITH_CONTEXT(context, yDesc);
    yDesc->SetDataType(xDesc->GetDataType());

    // mean.dtype = rstd.dtype = FLOAT
    auto meanDesc = context->GetOutputDesc(IDX_MEAN);
    OP_CHECK_NULL_WITH_CONTEXT(context, meanDesc);
    meanDesc->SetDataType(ge::DT_FLOAT);

    auto rstdDesc = context->GetOutputDesc(IDX_RSTD);
    OP_CHECK_NULL_WITH_CONTEXT(context, rstdDesc);
    rstdDesc->SetDataType(ge::DT_FLOAT);

    OP_LOGD(context->GetNodeName(), "End to do InferShapeDeepnorm");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(Deepnorm).InferShape(InferShapeDeepnorm);
} // namespace ops
