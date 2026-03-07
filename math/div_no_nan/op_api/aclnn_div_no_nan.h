/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OP_API_INC_ACLNN_DIV_NO_NAN_H_
#define OP_API_INC_ACLNN_DIV_NO_NAN_H_

#include "aclnn/aclnn_base.h"
#include "aclnn_util.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief aclnnDivNoNan的第一段接口，根据具体的计算流程，计算workspace大小。
 * @domain aclnn_math
 *
 * 算子功能：计算两个张量的安全除法，当除数为零时，结果返回零，避免产生NaN或Inf。
 * 计算公式：$$ out_i = (x2_i \neq 0) \; ? \; x1_i / x2_i \; : \; 0 $$
 *
 * 实现说明：
 * api计算的基本路径：
 * ```mermaid
 * graph LR
 *     A[(x1)] -->B([l0op::Contiguous])
 *     C[(x2)] -->D([l0op::Contiguous])
 *     B --> E([l0op::DivNoNan])
 *     D --> E
 *     E --> F([l0op::ViewCopy])
 *     F --> G[(out)]
 * ```
 *
 * @param [in] x1: npu device侧的aclTensor（被除数），
 * 数据类型支持 BFLOAT16、FLOAT16、FLOAT、INT32、UINT8、INT8，
 * 支持非连续的Tensor，数据格式支持ND，支持广播。
 * @param [in] x2: npu device侧的aclTensor（除数），
 * 数据类型与x1相同，支持非连续的Tensor，数据格式支持ND，支持广播。
 * @param [in] out: npu device侧的aclTensor（输出），
 * 数据类型与x1相同，支持非连续的Tensor，数据格式支持ND。
 * @param [out] workspaceSize: 返回用户需要在npu device侧申请的workspace大小。
 * @param [out] executor: 返回op执行器，包含算子计算流程。
 * @return aclnnStatus: 返回状态码。
 */
ACLNN_API aclnnStatus aclnnDivNoNanGetWorkspaceSize(const aclTensor* x1, const aclTensor* x2, aclTensor* out,
                                                    uint64_t* workspaceSize, aclOpExecutor** executor);

/**
 * @brief aclnnDivNoNan的第二段接口，用于执行计算。
 *
 * 算子功能：计算两个张量的安全除法，当除数为零时，结果返回零。
 * 计算公式：$$ out_i = (x2_i \neq 0) \; ? \; x1_i / x2_i \; : \; 0 $$
 *
 * @param [in] workspace: 在npu device侧申请的workspace内存起址。
 * @param [in] workspaceSize: 在npu device侧申请的workspace大小，由aclnnDivNoNanGetWorkspaceSize获取。
 * @param [in] executor: op执行器，包含了算子计算流程。
 * @param [in] stream: acl stream流。
 * @return aclnnStatus: 返回状态码。
 */
ACLNN_API aclnnStatus aclnnDivNoNan(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                    const aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif  // OP_API_INC_ACLNN_DIV_NO_NAN_H_
