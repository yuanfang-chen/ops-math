/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_rms_norm.h"
#include "op_api/op_common_util.h"
#include "op_api/op_executor.h"

#ifdef __cplusplus
extern "C" {
#endif

aclnnStatus aclnnRmsNormGetWorkspaceSize(
    const aclTensor* x,
    const aclTensor* weight,
    double epsilon,
    aclTensor* y,
    uint64_t* workspaceSize,
    aclOpExecutor** executor)
{
    OP_CHECK_NULL(x);
    OP_CHECK_NULL(weight);
    OP_CHECK_NULL(y);
    OP_CHECK_NULL(workspaceSize);
    OP_CHECK_NULL(executor);
    
    auto executorObj = g_opExecutorMgr.GetExecutor("RmsNorm");
    OP_CHECK_NULL(executorObj);
    
    auto opDesc = std::make_shared<OpDesc>("RmsNorm");
    opDesc->AddInputTensorDesc(x->desc);
    opDesc->AddInputTensorDesc(weight->desc);
    opDesc->AddOutputTensorDesc(y->desc);
    
    opDesc->AddAttr("epsilon", epsilon);
    
    *workspaceSize = executorObj->CalcWorkspaceSize(opDesc);
    *executor = reinterpret_cast<aclOpExecutor*>(executorObj);
    
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnRmsNorm(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor,
    aclrtStream stream)
{
    OP_CHECK_NULL(executor);
    
    auto executorObj = reinterpret_cast<OpExecutor*>(executor);
    executorObj->Run(workspace, workspaceSize, stream);
    
    return ACLNN_SUCCESS;
}

#ifdef __cplusplus
}
#endif
