/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_my_apply_adam_w_v2.h"
#include "my_apply_adam_w_v2.h"
#include "aclnn_kernels/cast.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"
#include "opdev/tensor_view_utils.h"
#include "opdev/platform.h"
#include "aclnn_util.h"

using namespace op;
#ifdef __cplusplus
extern "C" {
#endif

// 根据API定义，列出所能支持的所有dtype
static const std::initializer_list<op::DataType> ASCEND910B_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16, op::DataType::DT_BF16};

// 标量参数的数据类型支持列表（shape必须为[1]）
static const std::initializer_list<op::DataType> SCALAR_TENSOR_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16, op::DataType::DT_BF16};

// 参数非空检查
static bool CheckNotNull(
    const aclTensor* var,
    const aclTensor* m,
    const aclTensor* v,
    const aclTensor* grad,
    const aclTensor* beta1_power,
    const aclTensor* beta2_power,
    const aclTensor* lr,
    const aclTensor* weight_decay,
    const aclTensor* beta1,
    const aclTensor* beta2,
    const aclTensor* epsilon,
    const aclTensor* max_grad_norm,
    bool amsgrad)
{
    OP_CHECK_NULL(var, return false);
    OP_CHECK_NULL(m, return false);
    OP_CHECK_NULL(v, return false);
    OP_CHECK_NULL(grad, return false);
    OP_CHECK_NULL(beta1_power, return false);
    OP_CHECK_NULL(beta2_power, return false);
    OP_CHECK_NULL(lr, return false);
    OP_CHECK_NULL(weight_decay, return false);
    OP_CHECK_NULL(beta1, return false);
    OP_CHECK_NULL(beta2, return false);
    OP_CHECK_NULL(epsilon, return false);
    
    // amsgrad=true时，max_grad_norm必须提供
    if (amsgrad) {
        OP_CHECK_NULL(max_grad_norm, return false);
    }
    
    return true;
}

// 根据芯片版本获取支持的数据类型列表
static inline const std::initializer_list<op::DataType>& GetDtypeSupportListBySocVersion()
{
    auto curArch = GetCurrentPlatformInfo().GetCurNpuArch();
    OP_LOGI("MyApplyAdamWV2Aclnn", "curArch is %u", static_cast<uint32_t>(curArch));
    
    switch (curArch) {
        case NpuArch::DAV_2201:
        case NpuArch::DAV_3510: {
            return ASCEND910B_DTYPE_SUPPORT_LIST;
        }
        default: {
            // 其他架构暂不支持
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Unsupported NPU architecture: %u", static_cast<uint32_t>(curArch));
            return ASCEND910B_DTYPE_SUPPORT_LIST;
        }
    }
}

// Shape检查
static bool CheckShape(
    const aclTensor* var,
    const aclTensor* m,
    const aclTensor* v,
    const aclTensor* grad,
    const aclTensor* beta1_power,
    const aclTensor* beta2_power,
    const aclTensor* lr,
    const aclTensor* weight_decay,
    const aclTensor* beta1,
    const aclTensor* beta2,
    const aclTensor* epsilon,
    const aclTensor* max_grad_norm)
{
    // var、m、v、grad的shape必须完全相同
    OP_CHECK_SHAPE_NOT_EQUAL(m, var, return false);
    OP_CHECK_SHAPE_NOT_EQUAL(v, var, return false);
    OP_CHECK_SHAPE_NOT_EQUAL(grad, var, return false);
    
    // max_grad_norm的shape必须与var一致
    if (max_grad_norm != nullptr) {
        OP_CHECK_SHAPE_NOT_EQUAL(max_grad_norm, var, return false);
    }
    
    // 标量参数的shape必须为[1]
    if (beta1_power->Numel() != 1) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Numel of beta1_power must be 1, but got %lu.", beta1_power->Numel());
        return false;
    }
    
    if (beta2_power->Numel() != 1) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Numel of beta2_power must be 1, but got %lu.", beta2_power->Numel());
        return false;
    }
    
    if (lr->Numel() != 1) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Numel of lr must be 1, but got %lu.", lr->Numel());
        return false;
    }
    
    if (weight_decay->Numel() != 1) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Numel of weight_decay must be 1, but got %lu.", weight_decay->Numel());
        return false;
    }
    
    if (beta1->Numel() != 1) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Numel of beta1 must be 1, but got %lu.", beta1->Numel());
        return false;
    }
    
    if (beta2->Numel() != 1) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Numel of beta2 must be 1, but got %lu.", beta2->Numel());
        return false;
    }
    
    if (epsilon->Numel() != 1) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Numel of epsilon must be 1, but got %lu.", epsilon->Numel());
        return false;
    }
    
    return true;
}

// 数据类型一致性检查
static bool CheckDtypeConsistency(
    const aclTensor* var,
    const aclTensor* m,
    const aclTensor* v,
    const aclTensor* grad,
    const aclTensor* beta1_power,
    const aclTensor* beta2_power,
    const aclTensor* lr,
    const aclTensor* weight_decay,
    const aclTensor* beta1,
    const aclTensor* beta2,
    const aclTensor* epsilon,
    const aclTensor* max_grad_norm)
{
    auto varDtype = var->GetDataType();
    
    // m、v、grad的数据类型必须与var一致
    if (m->GetDataType() != varDtype) {
        OP_LOGE(
            ACLNN_ERR_PARAM_INVALID,
            "Dtype of m must be same as var, but got m: %s, var: %s.",
            op::ToString(m->GetDataType()).GetString(),
            op::ToString(varDtype).GetString());
        return false;
    }
    
    if (v->GetDataType() != varDtype) {
        OP_LOGE(
            ACLNN_ERR_PARAM_INVALID,
            "Dtype of v must be same as var, but got v: %s, var: %s.",
            op::ToString(v->GetDataType()).GetString(),
            op::ToString(varDtype).GetString());
        return false;
    }
    
    if (grad->GetDataType() != varDtype) {
        OP_LOGE(
            ACLNN_ERR_PARAM_INVALID,
            "Dtype of grad must be same as var, but got grad: %s, var: %s.",
            op::ToString(grad->GetDataType()).GetString(),
            op::ToString(varDtype).GetString());
        return false;
    }
    
    // max_grad_norm的数据类型必须与var一致
    if (max_grad_norm != nullptr && max_grad_norm->GetDataType() != varDtype) {
        OP_LOGE(
            ACLNN_ERR_PARAM_INVALID,
            "Dtype of max_grad_norm must be same as var, but got max_grad_norm: %s, var: %s.",
            op::ToString(max_grad_norm->GetDataType()).GetString(),
            op::ToString(varDtype).GetString());
        return false;
    }
    
    // 标量参数的数据类型必须与var一致
    if (beta1_power->GetDataType() != varDtype) {
        OP_LOGE(
            ACLNN_ERR_PARAM_INVALID,
            "Dtype of beta1_power must be same as var, but got beta1_power: %s, var: %s.",
            op::ToString(beta1_power->GetDataType()).GetString(),
            op::ToString(varDtype).GetString());
        return false;
    }
    
    if (beta2_power->GetDataType() != varDtype) {
        OP_LOGE(
            ACLNN_ERR_PARAM_INVALID,
            "Dtype of beta2_power must be same as var, but got beta2_power: %s, var: %s.",
            op::ToString(beta2_power->GetDataType()).GetString(),
            op::ToString(varDtype).GetString());
        return false;
    }
    
    if (lr->GetDataType() != varDtype) {
        OP_LOGE(
            ACLNN_ERR_PARAM_INVALID,
            "Dtype of lr must be same as var, but got lr: %s, var: %s.",
            op::ToString(lr->GetDataType()).GetString(),
            op::ToString(varDtype).GetString());
        return false;
    }
    
    if (weight_decay->GetDataType() != varDtype) {
        OP_LOGE(
            ACLNN_ERR_PARAM_INVALID,
            "Dtype of weight_decay must be same as var, but got weight_decay: %s, var: %s.",
            op::ToString(weight_decay->GetDataType()).GetString(),
            op::ToString(varDtype).GetString());
        return false;
    }
    
    if (beta1->GetDataType() != varDtype) {
        OP_LOGE(
            ACLNN_ERR_PARAM_INVALID,
            "Dtype of beta1 must be same as var, but got beta1: %s, var: %s.",
            op::ToString(beta1->GetDataType()).GetString(),
            op::ToString(varDtype).GetString());
        return false;
    }
    
    if (beta2->GetDataType() != varDtype) {
        OP_LOGE(
            ACLNN_ERR_PARAM_INVALID,
            "Dtype of beta2 must be same as var, but got beta2: %s, var: %s.",
            op::ToString(beta2->GetDataType()).GetString(),
            op::ToString(varDtype).GetString());
        return false;
    }
    
    if (epsilon->GetDataType() != varDtype) {
        OP_LOGE(
            ACLNN_ERR_PARAM_INVALID,
            "Dtype of epsilon must be same as var, but got epsilon: %s, var: %s.",
            op::ToString(epsilon->GetDataType()).GetString(),
            op::ToString(varDtype).GetString());
        return false;
    }
    
    return true;
}

// 完整的参数检查
static aclnnStatus CheckParams(
    const aclTensor* var,
    const aclTensor* m,
    const aclTensor* v,
    const aclTensor* grad,
    const aclTensor* beta1_power,
    const aclTensor* beta2_power,
    const aclTensor* lr,
    const aclTensor* weight_decay,
    const aclTensor* beta1,
    const aclTensor* beta2,
    const aclTensor* epsilon,
    const aclTensor* max_grad_norm,
    bool amsgrad)
{
    // 1. 检查参数是否为空指针
    CHECK_RET(
        CheckNotNull(var, m, v, grad, beta1_power, beta2_power, lr, weight_decay, beta1, beta2, epsilon, max_grad_norm, amsgrad),
        ACLNN_ERR_PARAM_NULLPTR);
    
    // 2. 检查输入的数据类型是否在API支持的数据类型范围之内
    const std::initializer_list<op::DataType> dtypeSupportList = GetDtypeSupportListBySocVersion();
    OP_CHECK_DTYPE_NOT_SUPPORT(var, dtypeSupportList, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_SUPPORT(m, dtypeSupportList, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_SUPPORT(v, dtypeSupportList, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_SUPPORT(grad, dtypeSupportList, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_SUPPORT(beta1_power, SCALAR_TENSOR_DTYPE_SUPPORT_LIST, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_SUPPORT(beta2_power, SCALAR_TENSOR_DTYPE_SUPPORT_LIST, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_SUPPORT(lr, SCALAR_TENSOR_DTYPE_SUPPORT_LIST, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_SUPPORT(weight_decay, SCALAR_TENSOR_DTYPE_SUPPORT_LIST, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_SUPPORT(beta1, SCALAR_TENSOR_DTYPE_SUPPORT_LIST, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_SUPPORT(beta2, SCALAR_TENSOR_DTYPE_SUPPORT_LIST, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_SUPPORT(epsilon, SCALAR_TENSOR_DTYPE_SUPPORT_LIST, return ACLNN_ERR_PARAM_INVALID);
    
    if (max_grad_norm != nullptr) {
        OP_CHECK_DTYPE_NOT_SUPPORT(max_grad_norm, dtypeSupportList, return ACLNN_ERR_PARAM_INVALID);
    }
    
    // 3. 检查数据类型一致性
    CHECK_RET(
        CheckDtypeConsistency(var, m, v, grad, beta1_power, beta2_power, lr, weight_decay, beta1, beta2, epsilon, max_grad_norm),
        ACLNN_ERR_PARAM_INVALID);
    
    // 4. 检查shape约束
    CHECK_RET(
        CheckShape(var, m, v, grad, beta1_power, beta2_power, lr, weight_decay, beta1, beta2, epsilon, max_grad_norm),
        ACLNN_ERR_PARAM_INVALID);
    
    // 5. 格式检查（仅支持ND格式）
    if (var->GetStorageFormat() != Format::FORMAT_ND) {
        OP_LOGW("Only support ND format for my_apply_adam_w_v2 operator.");
    }
    
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnMyApplyAdamWV2GetWorkspaceSize(
    aclTensor* var,
    aclTensor* m,
    aclTensor* v,
    const aclTensor* grad,
    aclTensor* beta1_power,
    aclTensor* beta2_power,
    const aclTensor* lr,
    const aclTensor* weight_decay,
    const aclTensor* beta1,
    const aclTensor* beta2,
    const aclTensor* epsilon,
    aclTensor* max_grad_norm,
    bool amsgrad,
    bool maximize,
    uint64_t* workspaceSize,
    aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(
        aclnnMyApplyAdamWV2,
        DFX_IN(
            var,
            m,
            v,
            grad,
            beta1_power,
            beta2_power,
            lr,
            weight_decay,
            beta1,
            beta2,
            epsilon,
            max_grad_norm,
            amsgrad,
            maximize),
        DFX_OUT());
    
    // 固定写法，创建OpExecutor
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
    
    // 固定写法，参数检查
    auto ret = CheckParams(var, m, v, grad, beta1_power, beta2_power, lr, weight_decay, beta1, beta2, epsilon, max_grad_norm, amsgrad);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    
    // 空tensor场景处理
    if (var->IsEmpty()) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }
    
    // 固定写法，将输入转换成连续的tensor
    auto varContiguous = l0op::Contiguous(var, uniqueExecutor.get());
    CHECK_RET(varContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    
    auto mContiguous = l0op::Contiguous(m, uniqueExecutor.get());
    CHECK_RET(mContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    
    auto vContiguous = l0op::Contiguous(v, uniqueExecutor.get());
    CHECK_RET(vContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    
    auto gradContiguous = l0op::Contiguous(grad, uniqueExecutor.get());
    CHECK_RET(gradContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    
    auto beta1PowerContiguous = l0op::Contiguous(beta1_power, uniqueExecutor.get());
    CHECK_RET(beta1PowerContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    
    auto beta2PowerContiguous = l0op::Contiguous(beta2_power, uniqueExecutor.get());
    CHECK_RET(beta2PowerContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    
    auto lrContiguous = l0op::Contiguous(lr, uniqueExecutor.get());
    CHECK_RET(lrContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    
    auto weightDecayContiguous = l0op::Contiguous(weight_decay, uniqueExecutor.get());
    CHECK_RET(weightDecayContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    
    auto beta1Contiguous = l0op::Contiguous(beta1, uniqueExecutor.get());
    CHECK_RET(beta1Contiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    
    auto beta2Contiguous = l0op::Contiguous(beta2, uniqueExecutor.get());
    CHECK_RET(beta2Contiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    
    auto epsilonContiguous = l0op::Contiguous(epsilon, uniqueExecutor.get());
    CHECK_RET(epsilonContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    
    auto maxGradNormContiguous = (max_grad_norm == nullptr) ? nullptr : l0op::Contiguous(max_grad_norm, uniqueExecutor.get());
    CHECK_RET(max_grad_norm == nullptr || maxGradNormContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    
    // 固定写法，调用MyApplyAdamWV2算子完成计算（inplace更新，无返回值）
    // 注意：需要const_cast因为L0算子需要可修改的指针
    l0op::MyApplyAdamWV2(
        const_cast<aclTensor*>(varContiguous),
        const_cast<aclTensor*>(mContiguous),
        const_cast<aclTensor*>(vContiguous),
        gradContiguous,
        const_cast<aclTensor*>(beta1PowerContiguous),
        const_cast<aclTensor*>(beta2PowerContiguous),
        lrContiguous,
        weightDecayContiguous,
        beta1Contiguous,
        beta2Contiguous,
        epsilonContiguous,
        const_cast<aclTensor*>(maxGradNormContiguous),
        amsgrad,
        maximize,
        uniqueExecutor.get());
    
    // 对于inplace操作，需要将计算结果拷贝回原始tensor（可能是非连续的）
    auto viewCopyResult = l0op::ViewCopy(varContiguous, var, uniqueExecutor.get());
    CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
    
    viewCopyResult = l0op::ViewCopy(mContiguous, m, uniqueExecutor.get());
    CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
    
    viewCopyResult = l0op::ViewCopy(vContiguous, v, uniqueExecutor.get());
    CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
    
    viewCopyResult = l0op::ViewCopy(beta1PowerContiguous, beta1_power, uniqueExecutor.get());
    CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
    
    viewCopyResult = l0op::ViewCopy(beta2PowerContiguous, beta2_power, uniqueExecutor.get());
    CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
    
    if (max_grad_norm != nullptr) {
        viewCopyResult = l0op::ViewCopy(maxGradNormContiguous, max_grad_norm, uniqueExecutor.get());
        CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }
    
    // 固定写法，获取计算过程中需要使用的workspace大小
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);  // 需要把uniqueExecutor持有executor转移给executor
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnMyApplyAdamWV2(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnMyApplyAdamWV2);
    // 固定写法，调用框架能力，完成计算
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
