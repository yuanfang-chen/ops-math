/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OP_API_INC_LEVEL0_MY_APPLY_ADAMW_H_
#define OP_API_INC_LEVEL0_MY_APPLY_ADAMW_H_

#include "opdev/op_executor.h"

namespace l0op {
/**
 * @brief MyApplyAdamw l0算子接口
 * @param var 输入参数张量
 * @param grad 梯度张量
 * @param expAvg 一阶动量张量
 * @param expAvgSq 二阶动量张量
 * @param learningRate 学习率
 * @param beta1 一阶动量衰减系数
 * @param beta2 二阶动量衰减系数
 * @param epsilon 数值稳定性项
 * @param weightDecay 权重衰减系数
 * @param step 训练步数
 * @param varOut 输出参数张量
 * @param expAvgOut 输出一阶动量张量
 * @param expAvgSqOut 输出二阶动量张量
 * @param executor 执行器
 * @return 输出张量元组(varOut, expAvgOut, expAvgSqOut)
 */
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
    aclOpExecutor* executor);

} // namespace l0op 

#endif // OP_API_INC_LEVEL0_MY_APPLY_ADAMW_H_