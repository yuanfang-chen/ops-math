/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * @file aclnn_my_apply_adam_w.cpp
 * @brief ACLNN interface implementation for my_apply_adam_w operator
 */

#include "aclnn_my_apply_adam_w.h"
#include "my_apply_adam_w.h"
#include "op_api/aclnn_check.h"
#include "opdev/aicpu/aicpu_task.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"
#include "opdev/tensor_view_utils.h"
#include "opdev/platform.h"

using namespace op;

static const std::initializer_list<op::DataType> ASCEND910B_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16, op::DataType::DT_BF16};

static bool CheckNotNull(
    const aclTensor* var, const aclTensor* m, const aclTensor* v, const aclTensor* grad,
    const aclTensor* lr, const aclTensor* beta1, const aclTensor* beta2,
    const aclTensor* eps, const aclTensor* weight_decay,
    const aclTensor* beta1_power, const aclTensor* beta2_power)
{
    OP_CHECK_NULL(var, return false);
    OP_CHECK_NULL(m, return false);
    OP_CHECK_NULL(v, return false);
    OP_CHECK_NULL(grad, return false);
    OP_CHECK_NULL(lr, return false);
    OP_CHECK_NULL(beta1, return false);
    OP_CHECK_NULL(beta2, return false);
    OP_CHECK_NULL(eps, return false);
    OP_CHECK_NULL(weight_decay, return false);
    OP_CHECK_NULL(beta1_power, return false);
    OP_CHECK_NULL(beta2_power, return false);
    return true;
}

static inline const std::initializer_list<op::DataType>& GetDtypeSupportListBySocVersion()
{
    auto curArch = GetCurrentPlatformInfo().GetCurNpuArch();
    OP_LOGI("MyApplyAdamWAclnn", "curArch is %u", static_cast<uint32_t>(curArch));
    switch (curArch) {
        case NpuArch::DAV_2201: {
            return ASCEND910B_DTYPE_SUPPORT_LIST;
        }
        default: {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Unsupported NPU architecture: %u", static_cast<uint32_t>(curArch));
            return ASCEND910B_DTYPE_SUPPORT_LIST;
        }
    }
}

// Check if data type is supported
static bool IsDtypeSupported(const aclTensor* var)
{
    return CheckType(var->GetDataType(), GetDtypeSupportListBySocVersion());
}

// Validate input parameters
static bool ValidateInputs(
    const aclTensor* var, const aclTensor* m, const aclTensor* v, const aclTensor* grad,
    const aclTensor* lr, const aclTensor* beta1, const aclTensor* beta2,
    const aclTensor* eps, const aclTensor* weight_decay,
    const aclTensor* beta1_power, const aclTensor* beta2_power)
{
    // Check data type consistency
    auto varDtype = var->GetDataType();
    if (varDtype != m->GetDataType() || varDtype != v->GetDataType() || varDtype != grad->GetDataType() ||
        varDtype != lr->GetDataType() || varDtype != beta1->GetDataType() || varDtype != beta2->GetDataType() ||
        varDtype != eps->GetDataType() || varDtype != weight_decay->GetDataType() ||
        varDtype != beta1_power->GetDataType() || varDtype != beta2_power->GetDataType()) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "All inputs must have the same data type");
        return false;
    }

    // Check shape consistency for tensor parameters
    auto varShape = var->GetViewShape();
    if (varShape != m->GetViewShape() || varShape != v->GetViewShape() || varShape != grad->GetViewShape()) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "var, m, v, grad must have the same shape");
        return false;
    }

    // Check scalar parameters have shape [1]
    Shape scalarShape({1});
    if (lr->GetViewShape() != scalarShape || beta1->GetViewShape() != scalarShape ||
        beta2->GetViewShape() != scalarShape || eps->GetViewShape() != scalarShape ||
        weight_decay->GetViewShape() != scalarShape || beta1_power->GetViewShape() != scalarShape ||
        beta2_power->GetViewShape() != scalarShape) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "lr, beta1, beta2, eps, weight_decay, beta1_power, beta2_power must be scalars");
        return false;
    }

    // Check data type is supported
    if (!IsDtypeSupported(var)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Data type %d is not supported", static_cast<int>(varDtype));
        return false;
    }

    return true;
}

aclnnStatus aclnnMyApplyAdamWGetWorkspaceSize(
    const aclTensor* var, const aclTensor* m, const aclTensor* v, const aclTensor* grad,
    const aclTensor* lr, const aclTensor* beta1, const aclTensor* beta2,
    const aclTensor* eps, const aclTensor* weight_decay,
    const aclTensor* beta1_power, const aclTensor* beta2_power,
    uint64_t* workspaceSize, aclOpExecutor** executor)
{
    // Check null pointers
    if (!CheckNotNull(var, m, v, grad, lr, beta1, beta2, eps, weight_decay, beta1_power, beta2_power)) {
        return ACLNN_ERR_PARAM_NULLPTR;
    }

    OP_CHECK_NULL(workspaceSize, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(executor, return ACLNN_ERR_PARAM_NULLPTR);

    // Validate inputs
    if (!ValidateInputs(var, m, v, grad, lr, beta1, beta2, eps, weight_decay, beta1_power, beta2_power)) {
        return ACLNN_ERR_PARAM_INVALID;
    }

    // Fixed写法，创建OpExecutor
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_COND(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR, "CREATE_EXECUTOR failed!");

    // For empty tensors
    if (var->IsEmpty()) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    // Call l0op::MyApplyAdamW to execute the kernel
    const aclTensor* my_apply_adam_w_out = nullptr;
    my_apply_adam_w_out = l0op::MyApplyAdamW(
        var, m, v, grad, lr, beta1, beta2, eps, weight_decay, beta1_power, beta2_power, uniqueExecutor.get());
    CHECK_COND(my_apply_adam_w_out != nullptr, ACLNN_ERR_INNER_NULLPTR, "MyApplyAdamW failed!");

    // Fixed写法，获取计算过程中需要使用的workspace大小
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);  // 需要把 uniqueExecutor持有executor转移给executor
    
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnMyApplyAdamW(
    void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    // Fixed写法，调用框架能力，完成计算
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
