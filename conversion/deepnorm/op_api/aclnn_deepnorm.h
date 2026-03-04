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
 * \file aclnn_deepnorm.h
 * \brief ACLNN interface for DeepNorm operator
 */

#ifndef ACLNN_DEEPNORM_H
#define ACLNN_DEEPNORM_H

#include "aclnn/aclnn_base.h"
#include "aclnn_util.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Get workspace size for DeepNorm operator
 *
 * @param x [IN] Input tensor x
 * @param gx [IN] Residual tensor gx
 * @param gamma [IN] Scale parameter gamma
 * @param beta [IN] Shift parameter beta
 * @param alpha [IN] Fusion coefficient (optional, default 0.3)
 * @param epsilon [IN] Numerical stability parameter (optional, default 1e-6)
 * @param mean [OUT] Mean output tensor
 * @param rstd [OUT] Reciprocal standard deviation output tensor
 * @param y [OUT] Normalized output tensor
 * @param workspaceSize [OUT] Workspace size
 * @param executor [OUT] Executor handle
 * @return int32_t ACL error code
 */
int32_t aclnnGetWorkspaceSizeDeepNorm(const aclTensor* x,
                                        const aclTensor* gx,
                                        const aclTensor* gamma,
                                        const aclTensor* beta,
                                        float alpha,
                                        float epsilon,
                                        aclTensor* mean,
                                        aclTensor* rstd,
                                        aclTensor* y,
                                        uint64_t* workspaceSize,
                                        aclOpExecutor** executor);

/**
 * @brief Execute DeepNorm operator
 *
 * @param workspace [IN] Workspace buffer
 * @param workspaceSize [IN] Workspace size
 * @param executor [IN] Executor handle
 * @return int32_t ACL error code
 */
int32_t aclnnInferShapeDeepNorm(const aclTensor* x,
                                  const aclTensor* gx,
                                  const aclTensor* gamma,
                                  const aclTensor* beta,
                                  float alpha,
                                  float epsilon,
                                  aclTensor* mean,
                                  aclTensor* rstd,
                                  aclTensor* y);

#ifdef __cplusplus
}
#endif

#endif // ACLNN_DEEPNORM_H
