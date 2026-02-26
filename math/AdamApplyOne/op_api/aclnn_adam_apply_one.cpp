/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn/aclnn_base.h"
#include "aclnn_util.h"
#include "op_api/aclnn_check.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_log.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/shape_utils.h"
#include "opdev/platform.h"
#include "opdev/data_type_utils.h"

using namespace op;

#ifdef __cplusplus
extern "C" {
#endif

static constexpr size_t MAX_DIM_LEN = 8;

static const std::initializer_list<op::DataType> DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16};

static bool CheckNotNull(const aclTensor* m, const aclTensor* v, const aclTensor* grad,
                         const aclScalar* beta1, const aclScalar* beta2,
                         aclTensor* mOut, aclTensor* vOut)
{
    OP_CHECK_NULL(m, return false);
    OP_CHECK_NULL(v, return false);
    OP_CHECK_NULL(grad, return false);
    OP_CHECK_NULL(beta1, return false);
    OP_CHECK_NULL(beta2, return false);
    OP_CHECK_NULL(mOut, return false);
    OP_CHECK_NULL(vOut, return false);
    return true;
}

static bool CheckShape(const aclTensor* m, const aclTensor* v, const aclTensor* grad,
                       const aclTensor* mOut, const aclTensor* vOut)
{
    OP_CHECK_MAX_DIM(m, MAX_DIM_LEN, return false);
    OP_CHECK_MAX_DIM(v, MAX_DIM_LEN, return false);
    OP_CHECK_MAX_DIM(grad, MAX_DIM_LEN, return false);

    OP_CHECK_SHAPE_NOT_EQUAL(m, v, return false);
    OP_CHECK_SHAPE_NOT_EQUAL(m, grad, return false);
    OP_CHECK_SHAPE_NOT_EQUAL(m, mOut, return false);
    OP_CHECK_SHAPE_NOT_EQUAL(m, vOut, return false);
    
    return true;
}

static aclnnStatus CheckParams(const aclTensor* m, const aclTensor* v, const aclTensor* grad,
                               const aclScalar* beta1, const aclScalar* beta2,
                               aclTensor* mOut, aclTensor* vOut)
{
    CHECK_RET(CheckNotNull(m, v, grad, beta1, beta2, mOut, vOut), ACLNN_ERR_PARAM_NULLPTR);

    OP_CHECK_DTYPE_NOT_SUPPORT(m, DTYPE_SUPPORT_LIST, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_SUPPORT(v, DTYPE_SUPPORT_LIST, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_SUPPORT(grad, DTYPE_SUPPORT_LIST, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_SUPPORT(mOut, DTYPE_SUPPORT_LIST, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_SUPPORT(vOut, DTYPE_SUPPORT_LIST, return ACLNN_ERR_PARAM_INVALID);

    OP_CHECK(m->GetDataType() == v->GetDataType(), 
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "m and v dtype should be same"),
             return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK(m->GetDataType() == grad->GetDataType(), 
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "m and grad dtype should be same"),
             return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK(m->GetDataType() == mOut->GetDataType(), 
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "m and mOut dtype should be same"),
             return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK(m->GetDataType() == vOut->GetDataType(), 
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "m and vOut dtype should be same"),
             return ACLNN_ERR_PARAM_INVALID);

    CHECK_RET(CheckShape(m, v, grad, mOut, vOut), ACLNN_ERR_PARAM_INVALID);

    return ACLNN_SUCCESS;
}

aclnnStatus aclnnAdamApplyOneGetWorkspaceSize(
    const aclTensor* m, const aclTensor* v, const aclTensor* grad,
    const aclScalar* beta1, const aclScalar* beta2,
    aclTensor* mOut, aclTensor* vOut,
    uint64_t* workspaceSize, aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnAdamApplyOne, DFX_IN(m, v, grad, beta1, beta2), DFX_OUT(mOut, vOut));

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    auto ret = CheckParams(m, v, grad, beta1, beta2, mOut, vOut);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    if (m->IsEmpty()) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    auto retLaunch = ADD_TO_LAUNCHER_LIST_AICORE(
        AdamApplyOne,
        OP_INPUT(m, v, grad),
        OP_OUTPUT(mOut, vOut),
        OP_ATTR(beta1->ToFloat(), beta2->ToFloat()));
    
    OP_CHECK(retLaunch == ACL_SUCCESS,
             OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "AdamApplyOne ADD_TO_LAUNCHER_LIST_AICORE failed."),
             return ACLNN_ERR_INNER_NULLPTR);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnAdamApplyOne(void* workspace, uint64_t workspaceSize,
                              aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnAdamApplyOne);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
