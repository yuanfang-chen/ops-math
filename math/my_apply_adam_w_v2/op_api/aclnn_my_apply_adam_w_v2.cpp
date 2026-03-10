/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_my_apply_adam_w_v2.h"
#include "my_apply_adam_w_v2.h"
#include "aclnn_kernels/cast.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn/opdev/common_types.h"
#include "aclnn/opdev/data_type_utils.h"
#include "aclnn/opdev/format_utils.h"
#include "aclnn/opdev/op_dfx.h"
#include "aclnn/opdev/op_executor.h"
#include "aclnn/opdev/op_log.h"
#include "aclnn/opdev/shape_utils.h"
#include "aclnn/opdev/tensor_view_utils.h"
#include "aclnn/opdev/platform.h"
#include "aclnnop/aclnn_util.h"

using namespace op;
#ifdef __cplusplus
extern "C" {
#endif

static const std::initializer_list<op::DataType> ASCEND910_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16};

static const std::initializer_list<op::DataType> ASCEND910B_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16, op::DataType::DT_BF16};

static const std::initializer_list<op::DataType> STEP_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT, op::DataType::DT_INT64};

static bool CheckNotNull(
    const aclTensor* varRef, const aclTensor* mRef, const aclTensor* vRef, const aclTensor* maxGradNormOptionalRef,
    const aclTensor* grad, const aclTensor* step, bool amsgrad)
{
    OP_CHECK_NULL(varRef, return false);
    OP_CHECK_NULL(mRef, return false);
    OP_CHECK_NULL(vRef, return false);
    if (amsgrad) {
        OP_CHECK_NULL(maxGradNormOptionalRef, return false);
    }
    OP_CHECK_NULL(grad, return false);
    OP_CHECK_NULL(step, return false);
    return true;
}

static inline const std::initializer_list<op::DataType>& GetDtypeSupportListBySocVersion()
{
    auto curArch = GetCurrentPlatformInfo().GetCurNpuArch();
    switch (curArch) {
        case NpuArch::DAV_2201:
        case NpuArch::DAV_3510: {
            return ASCEND910B_DTYPE_SUPPORT_LIST;
        }
        case NpuArch::DAV_1001: {
            return ASCEND910_DTYPE_SUPPORT_LIST;
        }
        default: {
            return ASCEND910_DTYPE_SUPPORT_LIST;
        }
    }
}

static bool CheckShape(
    const aclTensor* varRef, const aclTensor* mRef, const aclTensor* vRef, const aclTensor* maxGradNormOptionalRef,
    const aclTensor* grad, const aclTensor* step)
{
    OP_CHECK_SHAPE_NOT_EQUAL(mRef, varRef, return false);
    OP_CHECK_SHAPE_NOT_EQUAL(vRef, varRef, return false);
    if (maxGradNormOptionalRef != nullptr) {
        OP_CHECK_SHAPE_NOT_EQUAL(maxGradNormOptionalRef, varRef, return false);
    }
    OP_CHECK_SHAPE_NOT_EQUAL(grad, varRef, return false);
    if (step->Numel() != 1) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Numel of step must be 1, but got %lu.", step->Numel());
        return false;
    }
    return true;
}

static aclnnStatus CheckParams(
    const aclTensor* varRef, const aclTensor* mRef, const aclTensor* vRef, const aclTensor* maxGradNormOptionalRef,
    const aclTensor* grad, const aclTensor* step, bool amsgrad)
{
    CHECK_RET(CheckNotNull(varRef, mRef, vRef, maxGradNormOptionalRef, grad, step, amsgrad), ACLNN_ERR_PARAM_NULLPTR);

    const std::initializer_list<op::DataType> dtypeSupportList = GetDtypeSupportListBySocVersion();
    OP_CHECK_DTYPE_NOT_SUPPORT(varRef, dtypeSupportList, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_SUPPORT(mRef, dtypeSupportList, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_SUPPORT(vRef, dtypeSupportList, return ACLNN_ERR_PARAM_INVALID);
    if (maxGradNormOptionalRef != nullptr) {
        OP_CHECK_DTYPE_NOT_SUPPORT(maxGradNormOptionalRef, dtypeSupportList, return ACLNN_ERR_PARAM_INVALID);
    }
    OP_CHECK_DTYPE_NOT_SUPPORT(grad, dtypeSupportList, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_SUPPORT(step, STEP_DTYPE_SUPPORT_LIST, return ACLNN_ERR_PARAM_INVALID);

    CHECK_RET(CheckShape(varRef, mRef, vRef, maxGradNormOptionalRef, grad, step), ACLNN_ERR_PARAM_INVALID);

    return ACLNN_SUCCESS;
}

static inline bool IsNeedDtypeCast(
    const aclTensor* var, const aclTensor* m, const aclTensor* v, const aclTensor* maxGradNorm, const aclTensor* grad)
{
    bool isSameDtype = (var->GetDataType() == m->GetDataType()) && (var->GetDataType() == v->GetDataType()) &&
                       (var->GetDataType() == grad->GetDataType()) &&
                       (maxGradNorm == nullptr || var->GetDataType() == maxGradNorm->GetDataType());
    if (isSameDtype) {
        return false;
    }
    bool isOpsSupport = (var->GetDataType() == DataType::DT_FLOAT) && (m->GetDataType() == DataType::DT_FLOAT) &&
                        (v->GetDataType() == DataType::DT_FLOAT) &&
                        ((grad->GetDataType() == DataType::DT_FLOAT16 || grad->GetDataType() == DataType::DT_BF16)) &&
                        (maxGradNorm == nullptr || grad->GetDataType() == maxGradNorm->GetDataType());
    return !isOpsSupport;
}

static inline aclTensor* CheckAndExecuteTypeCast(
    bool isNeedCast, const aclTensor* input, aclOpExecutor* executor)
{
    if (input == nullptr) {
        return nullptr;
    }
    if (isNeedCast) {
        return const_cast<aclTensor*>(l0op::Cast(input, DataType::DT_FLOAT, executor));
    }
    return const_cast<aclTensor*>(input);
}

aclnnStatus aclnnMyApplyAdamWV2GetWorkspaceSize(
    aclTensor* varRef, aclTensor* mRef, aclTensor* vRef, aclTensor* maxGradNormOptionalRef, const aclTensor* grad,
    const aclTensor* step, float lr, float beta1, float beta2, float weightDecay, float eps, bool amsgrad,
    bool maximize, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    printf("[DEBUG] ENTER GetWorkspaceSize\n");
    fflush(stdout);
    
    auto uniqueExecutor = CREATE_EXECUTOR();
    printf("[DEBUG] after CREATE_EXECUTOR, uniqueExecutor=%p\n", (void*)uniqueExecutor.get());
    fflush(stdout);
    
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    // DEBUG: print executor info
    printf("[DEBUG] Before CheckParams, executor ptr=%p\n", (void*)executor);
    fflush(stdout);

    auto ret = CheckParams(varRef, mRef, vRef, maxGradNormOptionalRef, grad, step, amsgrad);
    printf("[DEBUG] after CheckParams, ret=%d\n", ret);
    fflush(stdout);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    if (varRef->IsEmpty()) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    printf("[DEBUG] calling l0op::Contiguous for var\n");
    fflush(stdout);
    auto varContiguous = l0op::Contiguous(varRef, uniqueExecutor.get());
    printf("[DEBUG] after varContiguous\n");
    fflush(stdout);
    CHECK_RET(varContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto mContiguous = l0op::Contiguous(mRef, uniqueExecutor.get());
    CHECK_RET(mContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto vContiguous = l0op::Contiguous(vRef, uniqueExecutor.get());
    CHECK_RET(vContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto maxGradNormContiguous =
        maxGradNormOptionalRef == nullptr ? nullptr : l0op::Contiguous(maxGradNormOptionalRef, uniqueExecutor.get());
    CHECK_RET(maxGradNormOptionalRef == nullptr || maxGradNormContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto gradContiguous = l0op::Contiguous(grad, uniqueExecutor.get());
    CHECK_RET(gradContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    bool isNeedCast = IsNeedDtypeCast(varContiguous, mContiguous, vContiguous, maxGradNormContiguous, gradContiguous);

    auto varCast = CheckAndExecuteTypeCast(isNeedCast, varContiguous, uniqueExecutor.get());
    CHECK_RET(varCast != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto mCast = CheckAndExecuteTypeCast(isNeedCast, mContiguous, uniqueExecutor.get());
    CHECK_RET(mCast != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto vCast = CheckAndExecuteTypeCast(isNeedCast, vContiguous, uniqueExecutor.get());
    CHECK_RET(vCast != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto maxGradNormCast = CheckAndExecuteTypeCast(isNeedCast, maxGradNormContiguous, uniqueExecutor.get());
    CHECK_RET(maxGradNormOptionalRef == nullptr || maxGradNormCast != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto gradCast = isNeedCast ? l0op::Cast(gradContiguous, DataType::DT_FLOAT, uniqueExecutor.get()) : gradContiguous;
    CHECK_RET(gradCast != nullptr, ACLNN_ERR_INNER_NULLPTR);

    l0op::MyApplyAdamWV2(
        varCast, mCast, vCast, maxGradNormCast, gradCast, step, lr, beta1, beta2, weightDecay, eps, amsgrad, maximize,
        uniqueExecutor.get());

    auto varOut = isNeedCast ? l0op::Cast(varCast, varRef->GetDataType(), uniqueExecutor.get()) : varCast;
    CHECK_RET(varOut != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto mOut = isNeedCast ? l0op::Cast(mCast, mRef->GetDataType(), uniqueExecutor.get()) : mCast;
    CHECK_RET(mOut != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto vOut = isNeedCast ? l0op::Cast(vCast, vRef->GetDataType(), uniqueExecutor.get()) : vCast;
    CHECK_RET(vOut != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto viewCopyResult = l0op::ViewCopy(varOut, varRef, uniqueExecutor.get());
    CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    viewCopyResult = l0op::ViewCopy(mOut, mRef, uniqueExecutor.get());
    CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    viewCopyResult = l0op::ViewCopy(vOut, vRef, uniqueExecutor.get());
    CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    if (maxGradNormOptionalRef != nullptr) {
        auto maxGradNormOut =
            (isNeedCast ? l0op::Cast(maxGradNormCast, maxGradNormOptionalRef->GetDataType(), uniqueExecutor.get()) :
                          maxGradNormCast);
        CHECK_RET(maxGradNormOut != nullptr, ACLNN_ERR_INNER_NULLPTR);

        viewCopyResult = l0op::ViewCopy(maxGradNormOut, maxGradNormOptionalRef, uniqueExecutor.get());
        CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnMyApplyAdamWV2(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    // L2_DFX_PHASE_2(aclnnMyApplyAdamWV2);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
