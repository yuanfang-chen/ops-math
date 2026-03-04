/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "ASAS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file aclnn_deepnorm.cpp
 * \brief ACLNN interface implementation for DeepNorm operator
 */

#include "aclnn_deepnorm.h"
#include "deepnorm.h"
#include "op_api/aclnn_check.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"
#include "opdev/tensor_view_utils.h"
#include "opdev/platform.h"

using namespace op;
#ifdef __cplusplus
extern "C" {
#endif

static constexpr float DEFAULT_ALPHA = 0.3f;
static constexpr float DEFAULT_EPSILON = 1e-6f;
static constexpr float ALPHA_MIN = 0.0f;
static constexpr float ALPHA_MAX = 1.0f;

static const std::initializer_list<op::DataType> ASCEND910_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16};

static const std::initializer_list<op::DataType> ARCH3510_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16, op::DataType::DT_BF16};

static const std::initializer_list<op::DataType> MEAN_RSTD_DTYPE_LIST = {
    op::DataType::DT_FLOAT};

static inline const std::initializer_list<op::DataType>& GetDtypeSupportListBySocVersion()
{
    auto curArch = GetCurrentPlatformInfo().GetCurNpuArch();
    switch (curArch) {
        case NpuArch::DAV_3510:
        case NpuArch::DAV_2201: {
            return ARCH3510_DTYPE_SUPPORT_LIST;
        }
        case NpuArch::DAV_1001: {
            return ASCEND910_DTYPE_SUPPORT_LIST;
        }
        default: {
            return ARCH3510_DTYPE_SUPPORT_LIST;
        }
    }
}

static inline bool CheckNotNull(const aclTensor* x, const aclTensor* gx,
                                   const aclTensor* gamma, const aclTensor* beta,
                                   aclTensor* mean, aclTensor* rstd, aclTensor* y)
{
    OP_CHECK_NULL(x, return false);
    OP_CHECK_NULL(gx, return false);
    OP_CHECK_NULL(gamma, return false);
    OP_CHECK_NULL(beta, return false);
    OP_CHECK_NULL(mean, return false);
    OP_CHECK_NULL(rstd, return false);
    OP_CHECK_NULL(y, return false);
    return true;
}

static inline bool CheckDataType(const aclTensor* x, const aclTensor* gx,
                                   const aclTensor* gamma, const aclTensor* beta)
{
    auto dtypeSupportList = GetDtypeSupportListBySocVersion();
    auto xDtype = x->GetDataType();
    auto gxDtype = gx->GetDataType();
    auto gammaDtype = gamma->GetDataType();
    auto betaDtype = beta->GetDataType();

    if (xDtype != gxDtype || xDtype != gammaDtype || xDtype != betaDtype) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "All input tensors must have the same data type.");
        return false;
    }

    auto it = std::find(dtypeSupportList.begin(), dtypeSupportList.end(), xDtype);
    if (it == dtypeSupportList.end()) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Unsupported data type for input tensors.");
        return false;
    }

    return true;
}

static inline bool CheckShape(const aclTensor* x, const aclTensor* gx,
                                const aclTensor* gamma, const aclTensor* beta)
{
    auto xShape = x->GetViewShape();
    auto gxShape = gx->GetViewShape();
    auto gammaShape = gamma->GetViewShape();
    auto betaShape = beta->GetViewShape();

    if (xShape.GetDimNum() != gxShape.GetDimNum()) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "x and gx must have the same rank.");
        return false;
    }

    for (size_t i = 0; i < xShape.GetDimNum(); ++i) {
        if (xShape.GetDim(i) != gxShape.GetDim(i)) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "x and gx must have the same shape.");
            return false;
        }
    }

    if (gammaShape.GetDimNum() != betaShape.GetDimNum()) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "gamma and beta must have the same rank.");
        return false;
    }

    for (size_t i = 0; i < gammaShape.GetDimNum(); ++i) {
        if (gammaShape.GetDim(i) != betaShape.GetDim(i)) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "gamma and beta must have the same shape.");
            return false;
        }
    }

    if (gammaShape.GetDimNum() > xShape.GetDimNum()) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "gamma/beta rank cannot be greater than x rank.");
        return false;
    }

    return true;
}

static inline bool CheckAlpha(float alpha)
{
    if (alpha < ALPHA_MIN || alpha > ALPHA_MAX) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "alpha must be in range [0.0, 1.0].");
        return false;
    }
    return true;
}

static inline bool CheckEpsilon(float epsilon)
{
    if (epsilon <= 0.0f) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "epsilon must be greater than 0.");
        return false;
    }
    return true;
}

aclnnStatus aclnnInferShapeDeepNorm(const aclTensor* x,
                                  const aclTensor* gx,
                                  const aclTensor* gamma,
                                  const aclTensor* beta,
                                  float alpha,
                                  float epsilon,
                                  aclTensor* mean,
                                  aclTensor* rstd,
                                  aclTensor* y)
{
    if (!CheckNotNull(x, gx, gamma, beta, mean, rstd, y)) {
        return ACLNN_ERR_PARAM_NULLPTR;
    }

    if (!CheckDataType(x, gx, gamma, beta)) {
        return ACLNN_ERR_PARAM_INVALID;
    }

    if (!CheckShape(x, gx, gamma, beta)) {
        return ACLNN_ERR_PARAM_INVALID;
    }

    if (!CheckAlpha(alpha)) {
        return ACLNN_ERR_PARAM_INVALID;
    }

    if (!CheckEpsilon(epsilon)) {
        return ACLNN_ERR_PARAM_INVALID;
    }

    return ACLNN_SUCCESS;
}

aclnnStatus aclnnGetWorkspaceSizeDeepNorm(const aclTensor* x,
                                        const aclTensor* gx,
                                        const aclTensor* gamma,
                                        const aclTensor* beta,
                                        float alpha,
                                        float epsilon,
                                        aclTensor* mean,
                                        aclTensor* rstd,
                                        aclTensor* y,
                                        uint64_t* workspaceSize,
                                        aclOpExecutor** executor)
{
    auto ret = aclnnInferShapeDeepNorm(x, gx, gamma, beta, alpha, epsilon, mean, rstd, y);
    if (ret != ACLNN_SUCCESS) {
        return ret;
    }

    auto opExecutor = new (std::nothrow) l0op::Deepnorm();
    OP_CHECK_NULL(opExecutor, return ACLNN_ERR_INNER);

    auto xTensor = TensorView(x);
    auto gxTensor = TensorView(gx);
    auto gammaTensor = TensorView(gamma);
    auto betaTensor = TensorView(beta);
    auto meanTensor = TensorView(mean);
    auto rstdTensor = TensorView(rstd);
    auto yTensor = TensorView(y);

    opExecutor->SetInput(xTensor);
    opExecutor->SetInput(gxTensor);
    opExecutor->SetInput(gammaTensor);
    opExecutor->SetInput(betaTensor);
    opExecutor->SetOutput(meanTensor);
    opExecutor->SetOutput(rstdTensor);
    opExecutor->SetOutput(yTensor);
    opExecutor->SetAttr("alpha", alpha);
    opExecutor->SetAttr("epsilon", epsilon);

    *workspaceSize = 0;
    *executor = opExecutor;

    return ACLNN_SUCCESS;
}

#ifdef __cplusplus
}
#endif
