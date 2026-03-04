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
 * \file deepnorm.cpp
 * \brief DeepNorm operator implementation
 */

#include "deepnorm.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"

using namespace op;
namespace l0op {

OP_TYPE_REGISTER(Deepnorm);

static const aclTensor* DeepnormAiCore(
    const aclTensor* x, const aclTensor* gx, const aclTensor* gamma, const aclTensor* beta,
    float alpha, float epsilon, aclTensor* mean, aclTensor* rstd, aclTensor* y,
    aclOpExecutor* executor)
{
    L0_DFX(DeepnormAiCore, x, gx, gamma, beta);

    ADD_TO_LAUNCHER_LIST_AICORE(
        Deepnorm, OP_ATTR_NAMES({"alpha", "epsilon"}), OP_INPUT(x, gx, gamma, beta),
        OP_OUTPUT(mean, rstd, y), OP_ATTR(alpha, epsilon));
    return y;
}

aclTensor* DeepnormD(const aclTensor* x, const aclTensor* gx, const aclTensor* gamma, const aclTensor* beta,
                        float alpha, float epsilon, aclOpExecutor* executor)
{
    auto xShape = x->GetViewShape();
    auto xDtype = x->GetDataType();
    auto xFormat = x->GetViewFormat();

    auto meanShape = xShape;
    auto gammaShape = gamma->GetViewShape();
    auto xRank = xShape.size();
    auto gammaRank = gammaShape.size();

    for (size_t i = 0; i < xRank; ++i) {
        if (i >= xRank - gammaRank) {
            meanShape[i] = 1;
        }
    }

    auto mean = executor->AllocTensor(meanShape, op::DataType::DT_FLOAT, xFormat);
    auto rstd = executor->AllocTensor(meanShape, op::DataType::DT_FLOAT, xFormat);
    auto y = executor->AllocTensor(xShape, xDtype, xFormat);

    DeepnormAiCore(x, gx, gamma, beta, alpha, epsilon, mean, rstd, y, executor);

    return y;
}

} // namespace l0op
