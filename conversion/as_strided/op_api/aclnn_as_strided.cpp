/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "op_api/aclnn_as_strided.h"
#include "conversion/as_strided/op_api/as_strided.h"
#include "opdev/op_log.h"
#include "opdev/op_dfx.h"
#include "opdev/common_types.h"
#include "opdev/make_op_executor.h"
#include "op_api/aclnn_check.h"

using namespace op;

#ifdef __cplusplus
extern "C" {
#endif

aclnnStatus aclnnAsStridedGetWorkspaceSize(
    const aclTensor* self, const aclIntArray* size, const aclIntArray* stride, const aclIntArray* storageOffset,
    aclTensor* out, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnAsStrided, DFX_IN(self, size, stride, storageOffset), DFX_OUT(out));
    CHECK_NOT_NULL(self, workspaceSize, executor);
    CHECK_NOT_NULL(size, workspaceSize, executor);
    CHECK_NOT_NULL(stride, workspaceSize, executor);
    CHECK_NOT_NULL(out, workspaceSize, executor);

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
    uniqueExecutor->AbandonCache();

    auto sizeTensor = uniqueExecutor->ConvertToTensor(size, op::ToOpDataType(ACL_INT64));
    auto strideTensor = uniqueExecutor->ConvertToTensor(stride, op::ToOpDataType(ACL_INT64));
    auto storageOffsetTensor = uniqueExecutor->ConvertToTensor(storageOffset, op::ToOpDataType(ACL_INT64));

    INFER_SHAPE(AsStrided, OP_INPUT(self, sizeTensor, strideTensor, storageOffsetTensor), OP_OUTPUT(out));

    auto result = l0op::AsStrided(self, out, sizeTensor, strideTensor, storageOffsetTensor, uniqueExecutor.get());
    CHECK_RET(result != nullptr, ACLNN_ERR_INNER_NULLPTR);

    *workspaceSize = uniqueExecutor->GetLinearWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnAsStrided(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, const aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnAsStrided);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
