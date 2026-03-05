/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "my_apply_adamw.h"
#include "opdev/op_log.h"
#include "opdev/op_dfx.h"
#include "opdev/shape_utils.h"
#include "opdev/make_op_executor.h"
#include "op_api/aclnn_check.h"

using namespace op;

namespace l0op {

OP_TYPE_REGISTER(MyApplyAdamw);

// AICORE算子kernel
static std::tuple<const aclTensor*, const aclTensor*, const aclTensor*> MyApplyAdamwAiCore(
    const aclTensor* var,
    const aclTensor* grad,
    const aclTensor* expAvg,
    const aclTensor* expAvgSq,
    double learningRate,
    double beta1,
    double beta2,
    double epsilon,
    double weightDecay,
    int64_t step,
    const aclTensor* varOut,
    const aclTensor* expAvgOut,
    const aclTensor* expAvgSqOut,
    aclOpExecutor* executor)
{
    L0_DFX(MyApplyAdamwAiCore, var, grad, expAvg, expAvgSq, learningRate, beta1, beta2, 
           epsilon, weightDecay, step, varOut, expAvgOut, expAvgSqOut);
    
    // 使用框架宏ADD_TO_LAUNCHER_LIST_AICORE，将AiCore MyApplyAdamw算子加入任务队列
    // MyApplyAdamw是算子的OpType
    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(
        MyApplyAdamw,
        // 输入张量
        OP_INPUT(var, grad, expAvg, expAvgSq),
        // 输入属性
        OP_ATTR(learningRate, beta1, beta2, epsilon, weightDecay, step),
        // 输出张量
        OP_OUTPUT(varOut, expAvgOut, expAvgSqOut));
    
    OP_CHECK(ret == ACLNN_SUCCESS, 
             OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "MyApplyAdamwAiCore ADD_TO_LAUNCHER_LIST_AICORE failed."),
             return std::make_tuple(nullptr, nullptr, nullptr));
    
    return std::make_tuple(varOut, expAvgOut, expAvgSqOut);
}

// l0算子接口实现
std::tuple<const aclTensor*, const aclTensor*, const aclTensor*> MyApplyAdamw(
    const aclTensor* var,
    const aclTensor* grad,
    const aclTensor* expAvg,
    const aclTensor* expAvgSq,
    double learningRate,
    double beta1,
    double beta2,
    double epsilon,
    double weightDecay,
    int64_t step,
    const aclTensor* varOut,
    const aclTensor* expAvgOut,
    const aclTensor* expAvgSqOut,
    aclOpExecutor* executor)
{
    // 调用AICore实现
    return MyApplyAdamwAiCore(var, grad, expAvg, expAvgSq, learningRate, beta1, beta2, 
                              epsilon, weightDecay, step, varOut, expAvgOut, expAvgSqOut, executor);
}

} // namespace l0op