/**
* Copyright (c) 2026 Huawei Technologies Co., Ltd.
* This program is free software, you can redistribute it and/or modify it under the terms and conditions of
* CANN Open Software License Agreement Version 2.0 (the "License").
* Please refer to the License for details. You may not use this file except in compliance with the License.
* THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
* INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
* See LICENSE in the root of the software repository for the full text of the License.
*/
    
/**
* 我们正常的版权申明，下面是我们的备注
*
* NOTE: Portions of this code were AI-generated and have been
* technically reviewed for functional accuracy and security
*/

/*
 * L0 算子接口声明 - LogAddExpV2
 * namespace l0op
 *
 * 供 L2 接口（aclnn_log_add_exp_v2.cpp）调用。
 * 不直接对外暴露，仅在 op_api 内部使用。
 */

#ifndef LOG_ADD_EXP_V2_L0_H_
#define LOG_ADD_EXP_V2_L0_H_

#include "aclnn/opdev/op_executor.h"
#include "aclnn/opdev/make_op_executor.h"

namespace l0op {

/**
 * @brief LogAddExpV2 L0 算子：out = log(exp(x) + exp(y))
 *
 * @param x        输入张量（连续，float32/float16/bfloat16）
 * @param y        输入张量（连续，与 x 同类型，支持广播）
 * @param executor 算子执行器
 * @return 输出张量指针（由 executor 管理生命周期），失败返回 nullptr
 */
const aclTensor* LogAddExpV2(const aclTensor* x, const aclTensor* y, aclOpExecutor* executor);

} // namespace l0op

#endif // LOG_ADD_EXP_V2_L0_H_
