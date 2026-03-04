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
#include "util/shape_util.h"

using namespace ge;
using namespace Ops::Base;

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
        gammaDimNum > xDimNum,
        OP_LOGE(context, "DeepNorm: gamma rank cannot be greater than x rank: %zu vs %zu", gammaDimNum, xDimNum),
        return ge::GRAPH_FAILED);

    // 检查 x 和 gx 的形状是否完全匹配
    for (size_t i = 0; i < xDimNum; i++) {
        OP_CHECK_IF(
            xShape->GetDim(i) != gxShape->GetDim(i),
            OP_LOGE(context, "DeepNorm: x and gx shape mismatch at dim %zu: %ld vs %ld", i, xShape->GetDim(i), gxShape->GetDim(i)),
            return ge::GRAPH_FAILED);
    }

    // 检查 gamma 和 beta 的形状是否完全匹配
    for (size_t i = 0; i < gammaDimNum; i++) {
        OP_CHECK_IF(
            gammaShape->GetDim(i) != betaShape->GetDim(i),
            OP_LOGE(context, "DeepNorm: gamma and beta shape mismatch at dim %zu: %ld vs %ld", i, gammaShape->GetDim(i), betaShape->GetDim(i)),
            return ge::GRAPH_FAILED);
    }

    // 检查 gamma 的形状是否与 x 的最后 gammaDimNum 个维度匹配
    for (size_t i = 0; i < gammaDimNum; i++) {
        auto xDimIndex = xDimNum - gammaDimNum + i;
        OP_CHECK_IF(
            gammaShape->GetDim(i) != xShape->GetDim(xDimIndex),
            OP_LOGE(context, "DeepNorm: gamma shape mismatch with x at dim %zu: %ld vs %ld", i, gammaShape->GetDim(i), xShape->GetDim(xDimIndex)),
            return ge::GRAPH_FAILED);
    }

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
        if (i >= xDimNum - gammaDimNum) {
            // 归约维度
            meanShape->SetDim(i, 1);
            rstdShape->SetDim(i, 1);
        } else {
            // 不归约维度
            meanShape->SetDim(i, xShape->GetDim(i));
            rstdShape->SetDim(i, xShape->GetDim(i));
        }
    }

    OP_LOGD(context->GetNodeName(), "End to do InferShapeDeepnorm");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(Deepnorm).InferShape(InferShapeDeepnorm);
} // namespace ops
