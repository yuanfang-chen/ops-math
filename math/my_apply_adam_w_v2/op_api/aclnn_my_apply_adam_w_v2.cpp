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

// Step tensor的数据类型支持列表
static const std::initializer_list<op::DataType> STEP_TENSOR_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT, op::DataType::DT_INT64};

// 参数非空检查
static bool CheckNotNull(
    const aclTensor* var,
    const aclTensor* m,
    const aclTensor* v,
    const aclTensor* grad,
    const aclTensor* step,
    const aclTensor* max_grad_norm,
    bool amsgrad)
{
    OP_CHECK_NULL(var, return false);
    OP_CHECK_NULL(m, return false);
    OP_CHECK_NULL(v, return false);
    OP_CHECK_NULL(grad, return false);
    OP_CHECK_NULL(step, return false);
    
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
    const aclTensor* step,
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
    
    // step的shape必须为[1]
    if (step->Numel() != 1) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Numel of step must be 1, but got %lu.", step->Numel());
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
    const aclTensor* step,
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
    
    // step的数据类型必须是float或int64
    if (step->GetDataType() != op::DataType::DT_FLOAT && step->GetDataType() != op::DataType::DT_INT64) {
        OP_LOGE(
            ACLNN_ERR_PARAM_INVALID,
            "Dtype of step must be float or int64, but got step: %s.",
            op::ToString(step->GetDataType()).GetString());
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
    const aclTensor* step,
    const aclTensor* max_grad_norm,
    bool amsgrad,
    double lr,
    double beta1,
    double beta2,
    double weight_decay,
    double epsilon)
{
    // 1. 检查参数是否为空指针
    CHECK_RET(
        CheckNotNull(var, m, v, grad, step, max_grad_norm, amsgrad),
        ACLNN_ERR_PARAM_NULLPTR);
    
    // 2. 检查输入的数据类型是否在API支持的数据类型范围之内
    const std::initializer_list<op::DataType> dtypeSupportList = GetDtypeSupportListBySocVersion();
    OP_CHECK_DTYPE_NOT_SUPPORT(var, dtypeSupportList, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_SUPPORT(m, dtypeSupportList, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_SUPPORT(v, dtypeSupportList, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_SUPPORT(grad, dtypeSupportList, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_SUPPORT(step, STEP_TENSOR_DTYPE_SUPPORT_LIST, return ACLNN_ERR_PARAM_INVALID);
    
    if (max_grad_norm != nullptr) {
        OP_CHECK_DTYPE_NOT_SUPPORT(max_grad_norm, dtypeSupportList, return ACLNN_ERR_PARAM_INVALID);
    }
    
    // 3. 检查数据类型一致性
    CHECK_RET(
        CheckDtypeConsistency(var, m, v, grad, step, max_grad_norm),
        ACLNN_ERR_PARAM_INVALID);
    
    // 4. 检查shape约束
    CHECK_RET(
        CheckShape(var, m, v, grad, step, max_grad_norm),
        ACLNN_ERR_PARAM_INVALID);
    
    // 5. 格式检查（仅支持ND格式）
    if (var->GetStorageFormat() != Format::FORMAT_ND) {
        OP_LOGW("Only support ND format for my_apply_adam_w_v2 operator.");
    }
    
    // 6. 检查超参数范围
    if (lr < 0.0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "lr must be >= 0, but got %f.", lr);
        return ACLNN_ERR_PARAM_INVALID;
    }
    
    if (beta1 < 0.0 || beta1 >= 1.0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "beta1 must be in [0, 1), but got %f.", beta1);
        return ACLNN_ERR_PARAM_INVALID;
    }
    
    if (beta2 < 0.0 || beta2 >= 1.0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "beta2 must be in [0, 1), but got %f.", beta2);
        return ACLNN_ERR_PARAM_INVALID;
    }
    
    if (weight_decay < 0.0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "weight_decay must be >= 0, but got %f.", weight_decay);
        return ACLNN_ERR_PARAM_INVALID;
    }
    
    if (epsilon <= 0.0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "epsilon must be > 0, but got %f.", epsilon);
        return ACLNN_ERR_PARAM_INVALID;
    }
    
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnMyApplyAdamWV2GetWorkspaceSize(
    aclTensor* var,
    aclTensor* m,
    aclTensor* v,
    const aclTensor* grad,
    const aclTensor* step,
    aclTensor* max_grad_norm,
    double lr,
    double beta1,
    double beta2,
    double weight_decay,
    double epsilon,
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
            step,
            max_grad_norm,
            lr,
            beta1,
            beta2,
            weight_decay,
            epsilon,
            amsgrad,
            maximize),
        DFX_OUT());
    
    // 固定写法，创建OpExecutor
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
    
    // 固定写法，参数检查
    auto ret = CheckParams(var, m, v, grad, step, max_grad_norm, amsgrad, lr, beta1, beta2, weight_decay, epsilon);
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
    
    auto stepContiguous = l0op::Contiguous(step, uniqueExecutor.get());
    CHECK_RET(stepContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    
    auto maxGradNormContiguous = (max_grad_norm == nullptr) ? nullptr : l0op::Contiguous(max_grad_norm, uniqueExecutor.get());
    CHECK_RET(max_grad_norm == nullptr || maxGradNormContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    
    // 固定写法，调用MyApplyAdamWV2算子完成计算（inplace更新，无返回值）
    // 注意：需要const_cast因为L0算子需要可修改的指针
    l0op::MyApplyAdamWV2(
        const_cast<aclTensor*>(varContiguous),
        const_cast<aclTensor*>(mContiguous),
        const_cast<aclTensor*>(vContiguous),
        gradContiguous,
        stepContiguous,
        const_cast<aclTensor*>(maxGradNormContiguous),
        static_cast<float>(lr),
        static_cast<float>(beta1),
        static_cast<float>(beta2),
        static_cast<float>(weight_decay),
        static_cast<float>(epsilon),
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
