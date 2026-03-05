/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to License for details. You may not use this file except in compliance with License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OP_API_INC_ADAM_APPLY_ONE_H_
#define OP_API_INC_ADAM_APPLY_ONE_H_

#include "aclnn/aclnn_base.h"
#include "aclnn_util.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief aclnnAdamApplyOne的第一段接口，根据具体的计算流程，计算workspace大小。
 * @domain aclnn_ops_train
 *
 * 算子功能：Adam优化算法的单步计算和更新，对模型中的一个参数完成Adam优化器的核心计算
 *
 * 计算公式：
 * output0 = input0^2 × mul3_x + input1 × mul2_x
 * output1 = input2 × mul0_x + input0 × mul1_x
 * output2 = input3 - (output1 / sqrt(output0) + add2_y) × input4
 *
 * @param [in] input0: npu device侧的aclTensor，数据类型支持BFLOAT16、FLOAT16、FLOAT。
 *                      支持非连续的Tensor，数据格式支持ND。
 * @param [in] input1: npu device侧的aclTensor，数据类型支持BFLOAT16、FLOAT16、FLOAT。
 *                      支持非连续的Tensor，数据格式支持ND。
 * @param [in] input2: npu device侧的aclTensor，数据类型支持BFLOAT16、FLOAT16、FLOAT。
 *                      支持非连续的Tensor，数据格式支持ND。
 * @param [in] input3: npu device侧的aclTensor，数据类型支持BFLOAT16、FLOAT16、FLOAT。
 *                      支持非连续的Tensor，数据格式支持ND。
 * @param [in] input4: npu device侧的aclTensor，数据类型支持BFLOAT16、FLOAT16、FLOAT。
 *                      支持非连续的Tensor，数据格式支持ND。
 * @param [in] mul0_x: npu device侧的aclTensor，数据类型支持BFLOAT16、FLOAT16、FLOAT。
 *                      支持非连续的Tensor，数据格式支持ND。
 * @param [in] mul1_x: npu device侧的aclTensor，数据类型支持BFLOAT16、FLOAT16、FLOAT。
 *                      支持非连续的Tensor，数据格式支持ND。
 * @param [in] mul2_x: npu device侧的aclTensor，数据类型支持BFLOAT16、FLOAT16、FLOAT。
 *                      支持非连续的Tensor，数据格式支持ND。
 * @param [in] mul3_x: npu device侧的aclTensor，数据类型支持BFLOAT16、FLOAT16、FLOAT。
 *                      支持非连续的Tensor，数据格式支持ND。
 * @param [in] add2_y: npu device侧的aclTensor，数据类型支持BFLOAT16、FLOAT16、FLOAT。
 *                      支持非连续的Tensor，数据格式支持ND。
 * @param [out] output0: npu device侧的aclTensor，数据类型与input0相同。
 * @param [out] output1: npu device侧的aclTensor，数据类型与input0相同。
 * @param [out] output2: npu device侧的aclTensor，数据类型与input0相同。
 * @param [out] workspace_size: 返回用户需要在npu device侧申请的workspace大小。
 * @param [out] executor: 返回op执行器，包含算子计算流程。
 * @return aclnnStatus: 返回状态码。
 */
ACLNN_API aclnnStatus aclnnAdamApplyOneGetWorkspaceSize(
    const aclTensor* input0, const aclTensor* input1, const aclTensor* input2,
    const aclTensor* input3, const aclTensor* input4, const aclTensor* mul0_x,
    const aclTensor* mul1_x, const aclTensor* mul2_x, const aclTensor* mul3_x,
    const aclTensor* add2_y, aclTensor* output0, aclTensor* output1,
    aclTensor* output2, uint64_t* workspaceSize, aclOpExecutor** executor);

/**
 * @brief aclnnAdamApplyOne的第二段接口，用于执行计算。
 *
 * 算子功能：Adam优化算法的单步计算和更新，对模型中的一个参数完成Adam优化器的核心计算
 *
 * 计算公式：
 * output0 = input0^2 × mul3_x + input1 × mul2_x
 * output1 = input2 × mul0_x + input0 × mul1_x
 * output2 = input3 - (output1 / sqrt(output0) + add2_y) × input4
 *
 * @param [in] workspace: 在npu device侧申请的workspace内存起址。
 * @param [in] workspaceSize: 在npu device侧申请的workspace大小，由第一段接口aclnnAdamApplyOneGetWorkspaceSize。
 * @param [in] stream: acl stream流。
 * @param [in] executor: op执行器，包含了算子计算流程。
 * @return aclnnStatus: 返回状态码。
 */
ACLNN_API aclnnStatus aclnnAdamApplyOne(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                      aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // OP_API_INC_ADAM_APPLY_ONE_H_
