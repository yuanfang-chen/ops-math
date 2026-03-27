/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OP_API_INC_LEVEL2_ACLNN_ALL_H_
#define OP_API_INC_LEVEL2_ACLNN_ALL_H_

#include "aclnn/aclnn_base.h"
#include "aclnn_util.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief aclnnAll的第一段接口，根据具体的计算流程，计算workspace大小。
 * @domain aclnn_math
 * 算子功能：对Tensor中的所有元素进行与运算。

 *
 * 计算图：
 * ```dot
 * digraph aclnn_all_flow {
 *   rankdir=LR;
 *   graph [fontname="Helvetica"];
 *   node [shape=box, style="rounded", fontname="Helvetica"];
 *   self [shape=oval, label="self"];
 *   dim [shape=oval, label="dim"];
 *   keepdim [shape=oval, label="keepdim"];
 *   contiguous [label="l0::Contiguous"];
 *   reduce_all [label="l0::ReduceAll"];
 *   view_copy [label="l0::ViewCopy"];
 *   out [shape=oval, label="out"];
 *
 *   self -> contiguous -> reduce_all -> view_copy -> out;
 *   dim -> reduce_all;
 *   keepdim -> reduce_all;
 * }
 * ```
 *
 * @param [in] self: 待进行all计算的入参。npu device侧的aclTensor，
 * 数据类型支持BOOL，数据格式支持ND，支持非连续的Tensor。
 * @param [in] dim: 需要压缩的维度，值需要在输入Tensor范围内，支持负数，数据类型支持INT
 * @param [in] keepdim: 输出张量`dim`是否与输入保持一致，数据类型支持BOOL
 * @param [out] workspace_size: 返回用户需要在npu device侧申请的workspace大小。
 * @param [out] executor: 返回op执行器，包含算子计算流程。
 * @return aclnnStatus: 返回状态码。
 */
ACLNN_API aclnnStatus aclnnAllGetWorkspaceSize(
    const aclTensor* self, const aclIntArray* dim, bool keepdim, aclTensor* out, uint64_t* workspaceSize,
    aclOpExecutor** executor);

/**
 * @brief aclnnAll的第二段接口，用于执行计算。
 * @param [in] workspace: 在npu device侧申请的workspace内存起址。
 * @param [in] workspace_size: 在npu device侧申请的workspace大小，由第一段接口aclnnAllGetWorkspaceSize获取。
 * @param [in] executor: op执行器，包含了算子计算流程。
 * @param [in] stream: acl stream流。
 * @return aclnnStatus: 返回状态码。
 */
ACLNN_API aclnnStatus
aclnnAll(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, const aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // OP_API_INC_LEVEL2_ACLNN_ALL_H_
