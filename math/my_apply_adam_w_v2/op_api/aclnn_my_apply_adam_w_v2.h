/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OP_API_INC_MY_APPLY_ADAM_W_V2_H_
#define OP_API_INC_MY_APPLY_ADAM_W_V2_H_

#include "aclnn/aclnn_base.h"

#ifdef __cplusplus
extern "C" {
#endif

aclnnStatus aclnnMyApplyAdamWV2GetWorkspaceSize(
    aclTensor* var,
    aclTensor* m,
    aclTensor* v,
    aclTensor* max_grad_norm,
    const aclTensor* grad,
    const aclTensor* step,
    float lr,
    float beta1,
    float beta2,
    float weight_decay,
    float epsilon,
    bool amsgrad,
    bool maximize,
    uint64_t* workspaceSize,
    aclOpExecutor** executor);

/**
 * @brief aclnnMyApplyAdamWV2的第二段接口，用于执行计算。
 *
 * 算子功能：实现 AdamW 优化器的参数更新
 *
 * @param [in] workspace: 在npu device侧申请的workspace内存起址。
 * @param [in] workspaceSize: 在npu device侧申请的workspace大小，由第一段接口获取。
 * @param [in] executor: op执行器，包含了算子计算流程。
 * @param [in] stream: acl stream流。
 * @return aclnnStatus: 返回状态码。
 */
aclnnStatus aclnnMyApplyAdamWV2(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor,
    aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // OP_API_INC_MY_APPLY_ADAM_W_V2_H_
