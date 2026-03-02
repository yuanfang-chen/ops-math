/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of the
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * You may not use the file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file my_apply_adam_w.cpp
 * \brief MyApplyAdamW op_api implementation
 */

#include "my_apply_adam_w.h"
#include "op_api/aclnn_check.h"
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

// 支持的数据类型列表
static const std::initializer_list<DataType> AICORE_DTYPE_SUPPORT_LIST = {
    DataType::DT_FLOAT, DataType::DT_FLOAT16, DataType::DT_BF16
};

// 检查数据类型是否支持
static inline bool IsAiCoreSupport(const aclTensor* tensor)
{
    return CheckType(tensor->GetDataType(), AICORE_DTYPE_SUPPORT_LIST);
}

// 检查 shape 是否一致
static bool CheckSameShape(const aclTensor* var, const aclTensor* m, const aclTensor* v, const aclTensor* grad)
{
    const auto& varShape = var->GetViewShape();
    const auto& mShape = m->GetViewShape();
    const auto& vShape = v->GetViewShape();
    const auto& gradShape = grad->GetViewShape();
    
    if (varShape != mShape || varShape != vShape || varShape != gradShape) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, 
            "All input tensors must have the same shape. var: %s, m: %s, v: %s, grad: %s",
            op::ToString(varShape).GetString(),
            op::ToString(mShape).GetString(),
            op::ToString(vShape).GetString(),
            op::ToString(gradShape).GetString());
        return false;
    }
    return true;
}

// 检查数据类型是否一致
static bool CheckSameDtype(const aclTensor* var, const aclTensor* m, const aclTensor* v, const aclTensor* grad)
{
    auto varDtype = var->GetDataType();
    auto mDtype = m->GetDataType();
    auto vDtype = v->GetDataType();
    auto gradDtype = grad->GetDataType();
    
    if (varDtype != mDtype || varDtype != vDtype || varDtype != gradDtype) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, 
            "All input tensors must have the same dtype. var: %s, m: %s, v: %s, grad: %s",
            op::ToString(varDtype).GetString(),
            op::ToString(mDtype).GetString(),
            op::ToString(vDtype).GetString(),
            op::ToString(gradDtype).GetString());
        return false;
    }
    return true;
}

// 检查参数有效性
static bool CheckParams(float lr, float beta1, float beta2, float epsilon, float weight_decay)
{
    if (lr <= 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "lr must be positive, got %f", lr);
        return false;
    }
    if (beta1 < 0 || beta1 >= 1) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "beta1 must be in [0, 1), got %f", beta1);
        return false;
    }
    if (beta2 < 0 || beta2 >= 1) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "beta2 must be in [0, 1), got %f", beta2);
        return false;
    }
    if (epsilon <= 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "epsilon must be positive, got %f", epsilon);
        return false;
    }
    if (weight_decay < 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "weight_decay must be non-negative, got %f", weight_decay);
        return false;
    }
    return true;
}

// AI Core 算子 kernel
static const aclTensor* MyApplyAdamWAiCore(
    const aclTensor* var,
    const aclTensor* m,
    const aclTensor* v,
    const aclTensor* grad,
    float lr,
    float beta1,
    float beta2,
    float epsilon,
    float weight_decay,
    aclOpExecutor* executor)
{
    L0_DFX(MyApplyAdamWAiCore, var, m, v, grad);
    
    // 将算子加入任务队列
    // MyApplyAdamW 是算子的 OpType
    // 输入: var, m, v, grad
    // 输出: var, m, v (原地更新)
    // 属性: lr, beta1, beta2, epsilon, weight_decay
    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(
        MyApplyAdamW,
        OP_ATTR_NAMES(lr, beta1, beta2, epsilon, weight_decay),
        OP_INPUT(var, m, v, grad),
        OP_OUTPUT(var, m, v));
    
    OP_CHECK(
        ret == ACL_SUCCESS,
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "MyApplyAdamWAiCore ADD_TO_LAUNCHER_LIST_AICORE failed."),
        return nullptr);
    
    return var;
}

const aclTensor* MyApplyAdamW(
    const aclTensor* var,
    const aclTensor* m,
    const aclTensor* v,
    const aclTensor* grad,
    float lr,
    float beta1,
    float beta2,
    float epsilon,
    float weight_decay,
    aclOpExecutor* executor)
{
    // 检查输入张量非空
    OP_CHECK_NULL(var, m, v, grad, executor);
    
    // 检查 shape 一致
    OP_CHECK(CheckSameShape(var, m, v, grad), return nullptr);
    
    // 检查 dtype 一致
    OP_CHECK(CheckSameDtype(var, m, v, grad), return nullptr);
    
    // 检查数据类型支持
    OP_CHECK(IsAiCoreSupport(var), 
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Unsupported dtype: %s", op::ToString(var->GetDataType()).GetString()),
        return nullptr);
    
    // 检查参数有效性
    OP_CHECK(CheckParams(lr, beta1, beta2, epsilon, weight_decay), return nullptr);
    
    return MyApplyAdamWAiCore(var, m, v, grad, lr, beta1, beta2, epsilon, weight_decay, executor);
}

} // namespace l0op