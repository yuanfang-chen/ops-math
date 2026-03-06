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
 * @file my_apply_adam_w.cpp
 * @brief L0 operator implementation for my_apply_adam_w
 */

#include "my_apply_adam_w.h"
#include "op_api/aclnn_check.h"
#include "opdev/aicpu/aicpu_task.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_log.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/shape_utils.h"
#include "opdev/platform.h"

using namespace op;

namespace l0op {

OP_TYPE_REGISTER(MyApplyAdamW);

static const std::initializer_list<DataType> ASCEND910B_AICORE_DTYPE_SUPPORT_LIST = {
    DataType::DT_FLOAT, DataType::DT_FLOAT16, DataType::DT_BF16};

// Check if data type is supported for AI Core
static inline bool IsAiCoreSupport(const aclTensor* var)
{
    return CheckType(var->GetDataType(), ASCEND910B_AICORE_DTYPE_SUPPORT_LIST);
}

// AI Core kernel
static const aclTensor* MyApplyAdamWAiCore(
    const aclTensor* var, const aclTensor* m, const aclTensor* v, const aclTensor* grad,
    const aclTensor* lr, const aclTensor* beta1, const aclTensor* beta2,
    const aclTensor* eps, const aclTensor* weight_decay,
    const aclTensor* beta1_power, const aclTensor* beta2_power,
    aclOpExecutor* executor)
{
    // Since my_apply_adam_w is an in-place operation, we don't allocate new output tensors
    // Instead, we return the first input tensor (var)
    L0_DFX(MyApplyAdamWAiCore, var, m, v, grad);
    
    // For AI Core, we need to call the kernel through the framework
    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(
        MyApplyAdamW,
        OP_INPUT(var, m, v, grad, lr, beta1, beta2, eps, weight_decay, beta1_power, beta2_power),
        OP_OUTPUT(const_cast<aclTensor*>(var), const_cast<aclTensor*>(m), const_cast<aclTensor*>(v)));
    OP_CHECK(
        ret == ACL_SUCCESS, 
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "MyApplyAdamWAiCore ADD_TO_LAUNCHER_LIST_AICORE failed."),
        return nullptr);
    
    return var;
}

// AI CPU kernel (fallback)
static const aclTensor* MyApplyAdamWAiCpu(
    const aclTensor* var, const aclTensor* m, const aclTensor* v, const aclTensor* grad,
    const aclTensor* lr, const aclTensor* beta1, const aclTensor* beta2,
    const aclTensor* eps, const aclTensor* weight_decay,
    const aclTensor* beta1_power, const aclTensor* beta2_power,
    aclOpExecutor* executor)
{
    L0_DFX(MyApplyAdamWAiCpu, var, m, v, grad);

    static internal::AicpuTaskSpace space("MyApplyAdamW");
    auto ret = ADD_TO_LAUNCHER_LIST_AICPU(
        MyApplyAdamW,
        OP_ATTR_NAMES(),
        OP_INPUT(var, m, v, grad, lr, beta1, beta2, eps, weight_decay, beta1_power, beta2_power),
        OP_OUTPUT(const_cast<aclTensor*>(var), const_cast<aclTensor*>(m), const_cast<aclTensor*>(v)));
    OP_CHECK(
        ret == ACL_SUCCESS,
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "MyApplyAdamWAiCpu ADD_TO_LAUNCHER_LIST_AICPU failed."),
        return nullptr);

    return var;
}

const aclTensor* MyApplyAdamW(
    const aclTensor* var, const aclTensor* m, const aclTensor* v, const aclTensor* grad,
    const aclTensor* lr, const aclTensor* beta1, const aclTensor* beta2,
    const aclTensor* eps, const aclTensor* weight_decay,
    const aclTensor* beta1_power, const aclTensor* beta2_power,
    aclOpExecutor* executor)
{
    // Validate inputs
    OP_CHECK_NULL(var, return nullptr);
    OP_CHECK_NULL(m, return nullptr);
    OP_CHECK_NULL(v, return nullptr);
    OP_CHECK_NULL(grad, return nullptr);
    OP_CHECK_NULL(lr, return nullptr);
    OP_CHECK_NULL(beta1, return nullptr);
    OP_CHECK_NULL(beta2, return nullptr);
    OP_CHECK_NULL(eps, return nullptr);
    OP_CHECK_NULL(weight_decay, return nullptr);
    OP_CHECK_NULL(beta1_power, return nullptr);
    OP_CHECK_NULL(beta2_power, return nullptr);
    OP_CHECK_NULL(executor, return nullptr);

    // Check data type consistency
    auto varDtype = var->GetDataType();
    if (varDtype != m->GetDataType() || varDtype != v->GetDataType() || varDtype != grad->GetDataType() ||
        varDtype != lr->GetDataType() || varDtype != beta1->GetDataType() || varDtype != beta2->GetDataType() ||
        varDtype != eps->GetDataType() || varDtype != weight_decay->GetDataType() ||
        varDtype != beta1_power->GetDataType() || varDtype != beta2_power->GetDataType()) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "All inputs must have the same data type");
        return nullptr;
    }

    // Check shape consistency
    auto varShape = var->GetViewShape();
    if (varShape != m->GetViewShape() || varShape != v->GetViewShape() || varShape != grad->GetViewShape()) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "var, m, v, grad must have the same shape");
        return nullptr;
    }

    // For now, use AI Core if supported
    if (IsAiCoreSupport(var)) {
        return MyApplyAdamWAiCore(var, m, v, grad, lr, beta1, beta2, eps, weight_decay, beta1_power, beta2_power, executor);
    }

    return MyApplyAdamWAiCpu(var, m, v, grad, lr, beta1, beta2, eps, weight_decay, beta1_power, beta2_power, executor);
}

} // namespace l0op
