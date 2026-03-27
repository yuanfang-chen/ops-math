/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OP_API_INC_ACLNN_LOGSUMEXP_H_
#define OP_API_INC_ACLNN_LOGSUMEXP_H_

#include "aclnn/aclnn_base.h"
#include "aclnnop/aclnn_util.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief aclnnLogSumExp 的第一段接口，根据输入 shape、axes 与 keepDim 计算执行计划和 workspace 大小。
 * 功能描述：返回输入 Tensor 在指定维度上的指数求和对数结果，即 `log(sum(exp(x)))`。
 * @domain aclnn_math
 * @param [in] self
 * 输入 Tensor，当前实现支持 FLOAT16、FLOAT32、BFLOAT16，格式仅支持 ND，支持非连续 Tensor。
 * @param [in] dim
 * 规约维度数组，支持空轴、负轴和重复轴去重。空轴表示对全部维度规约。
 * @param [in] keepDim
 * 是否保留被规约维度，保留时对应维度大小置为 1。
 * @param [out] out
 * 输出 Tensor，dtype 必须与 self 一致，shape 必须与 `self + dim + keepDim` 的推导结果一致。
 * @param [out] workspaceSize
 * 返回用户需要在 NPU device 侧申请的 workspace 大小。
 * @param [out] executor
 * 返回算子执行器，内部保存了本次调用的计算流程。
 * @return aclnnStatus
 * 返回状态码。
 */

ACLNN_API aclnnStatus aclnnLogSumExpGetWorkspaceSize(
    const aclTensor* self,
    const aclIntArray* dim,
    bool keepDim,
    aclTensor* out,
    uint64_t* workspaceSize,
    aclOpExecutor** executor);

/**
 * @brief aclnnLogSumExp 的第二段接口，用于执行第一段接口生成的计算计划。
 * 功能描述：执行稳定形式 `max + log(sum(exp(x - max)))` 的规约计算。
 * @domain aclnn_math
 * 实现说明：
 * ```mermaid
 * flowchart TD
 *     A[self / dim / keepDim / out] --> B[参数校验: 空指针、dtype、format、shape]
 *     B --> C{self 是否为空 Tensor}
 *     C -->|是| D[Fill(-INF) 并 ViewCopy 到 out]
 *     C -->|否| E[l0op::Contiguous(self)]
 *     E --> F[l0op::ReduceLogSumExp]
 *     F --> G[CheckShapeAndScalarSame]
 *     G --> H[l0op::ViewCopy(result, out)]
 *     H --> I[CommonOpExecutorRun]
 *     D --> I
 * ```
 * @param [in] workspace
 * 在 NPU device 侧申请的 workspace 首地址。
 * @param [in] workspaceSize
 * 在 NPU device 侧申请的 workspace 大小，由 aclnnLogSumExpGetWorkspaceSize 返回。
 * @param [in] executor
 * 第一段接口返回的执行器。
 * @param [in] stream
 * 执行该算子的 acl stream。
 * @return aclnnStatus
 * 返回状态码。
 */
ACLNN_API aclnnStatus aclnnLogSumExp(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor,
    aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif  // OP_API_INC_ACLNN_LOGSUMEXP_H_
