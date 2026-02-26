/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file aclnn_my_tensor_equal.h
 * \brief ACLNN interface for MyTensorEqual
 */

#ifndef ACLNN_MY_TENSOR_EQUAL_H_
#define ACLNN_MY_TENSOR_EQUAL_H_

#include "aclnn_kernels/ops/aclnn_common.h"
#include "aclnn_kernels/ops/aclnn_base.h"
#include "acl/acl.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Get workspace size for MyTensorEqual operation
 *
 * @param self First input tensor
 * @param other Second input tensor
 * @param out Output tensor (BOOL type, shape [1])
 * @param workspaceSize Output workspace size
 * @param executor Output executor
 * @return aclnnStatus
 */
aclnnStatus aclnnMyTensorEqualGetWorkspaceSize(
    const aclTensor* self,
    const aclTensor* other,
    aclTensor* out,
    uint64_t* workspaceSize,
    aclOpExecutor** executor);

/**
 * @brief Execute MyTensorEqual operation
 *
 * @param workspace Workspace memory
 * @param workspaceSize Workspace size
 * @param executor Executor
 * @param stream Stream
 * @return aclnnStatus
 */
aclnnStatus aclnnMyTensorEqual(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor,
    aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif  // ACLNN_MY_TENSOR_EQUAL_H_
