/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_my_rms_norm.h"
#include "my_rms_norm.h"
#include "aclnn_kernels/contiguous.h"
#include "opdev/op_log.h"
#include "opdev/op_dfx.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/platform.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "op_api/op_api_def.h"
#include "op_api/aclnn_check.h"

using namespace op;

#ifdef __cplusplus
extern "C" {
#endif

static const std::initializer_list<DataType> DTYPE_SUPPORT_LIST = {
    DataType::DT_FLOAT, DataType::DT_FLOAT16, DataType::DT_BF16};

static bool CheckNotNull(const aclTensor* x, const aclTensor* weight, const aclTensor* y)
{
    OP_CHECK_NULL(x, return false);
    OP_CHECK_NULL(weight, return false);
    OP_CHECK_NULL(y, return false);

    return true;
}

static bool CheckDtypeValid(const aclTensor* x, const aclTensor* weight, const aclTensor* y)
{
    OP_CHECK_DTYPE_NOT_SUPPORT(x, DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_MATCH(weight, x->GetDataType(), return false);
    OP_CHECK_DTYPE_NOT_MATCH(y, x->GetDataType(), return false);

    return true;
}

static bool CheckFormat(const aclTensor* x, const aclTensor* weight, const aclTensor* y)
{
    (void)weight;
    if (x->GetStorageFormat() != y->GetStorageFormat()) {
        OP_LOGE(
            ACLNN_ERR_PARAM_INVALID, "Format of input and output should be equal. x [%s], y [%s].",
            ToString(x->GetStorageFormat()).GetString(), ToString(y->GetStorageFormat()).GetString());
        return false;
    }

    if (IsPrivateFormat(x->GetStorageFormat())) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Format only support ND.");
        return false;
    }

    return true;
}

static bool CheckShape(const aclTensor* x, const aclTensor* weight, const aclTensor* y)
{
    OP_CHECK_SHAPE_NOT_EQUAL(x, y, return false);

    auto xShape = x->GetViewShape();
    auto weightShape = weight->GetViewShape();

    if (xShape.GetDimNum() == 0 || weightShape.GetDimNum() != 1) {
        OP_LOGE(
            ACLNN_ERR_PARAM_INVALID,
            "x should have at least 1 dimension, weight should be 1D. x dims: %zu, weight dims: %zu",
            xShape.GetDimNum(), weightShape.GetDimNum());
        return false;
    }

    if (xShape.GetDim(xShape.GetDimNum() - 1) != weightShape.GetDim(0)) {
        OP_LOGE(
            ACLNN_ERR_PARAM_INVALID, "x last dimension should equal weight dimension. x last dim: %ld, weight dim: %ld",
            xShape.GetDim(xShape.GetDimNum() - 1), weightShape.GetDim(0));
        return false;
    }

    OP_CHECK_MAX_DIM(x, MAX_SUPPORT_DIMS_NUMS, return false);
    return true;
}

static aclnnStatus CheckParams(const aclTensor* x, const aclTensor* weight, double epsilon, const aclTensor* y)
{
    (void)epsilon;
    CHECK_RET(CheckNotNull(x, weight, y), ACLNN_ERR_PARAM_NULLPTR);
    CHECK_RET(CheckDtypeValid(x, weight, y), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckFormat(x, weight, y), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckShape(x, weight, y), ACLNN_ERR_PARAM_INVALID);

    return ACLNN_SUCCESS;
}

aclnnStatus aclnnMyRmsNormGetWorkspaceSize(
    const aclTensor* x, const aclTensor* weight, double epsilon, aclTensor* y, uint64_t* workspaceSize,
    aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnMyRmsNorm, DFX_IN(x, weight), DFX_OUT(y));

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    auto ret = CheckParams(x, weight, epsilon, y);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    if (x->IsEmpty()) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    auto xContiguous = l0op::Contiguous(x, uniqueExecutor.get());
    CHECK_RET(xContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto weightContiguous = l0op::Contiguous(weight, uniqueExecutor.get());
    CHECK_RET(weightContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto rmsNormResult = l0op::MyRmsNorm(xContiguous, weightContiguous, epsilon, uniqueExecutor.get());
    CHECK_RET(rmsNormResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto viewCopyResult = l0op::ViewCopy(rmsNormResult, y, uniqueExecutor.get());
    CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnMyRmsNorm(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnMyRmsNorm);

    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
