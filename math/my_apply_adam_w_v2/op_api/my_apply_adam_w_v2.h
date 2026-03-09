/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OP_API_INC_LEVEL0_OP_MY_APPLY_ADAM_W_V2_H_
#define OP_API_INC_LEVEL0_OP_MY_APPLY_ADAM_W_V2_H_

#include "opdev/op_executor.h"

namespace l0op {
/**
 * @brief L0层MyApplyAdamWV2算子接口
 * 
 * 功能：封装底层kernel调用，提供给ACLNN层使用
 * 
 * @param var [in|out] 待更新的权重参数
 * @param m [in|out] 一阶动量
 * @param v [in|out] 二阶动量
 * @param grad [in] 梯度数据
 * @param beta1_power [in|out] β₁^{t-1}，更新后返回β₁^t
 * @param beta2_power [in|out] β₂^{t-1}，更新后返回β₂^t
 * @param lr [in] 学习率
 * @param weight_decay [in] 权重衰减系数
 * @param beta1 [in] 一阶动量衰减系数
 * @param beta2 [in] 二阶动量衰减系数
 * @param epsilon [in] 数值稳定性常数
 * @param max_grad_norm [in|out，可选] AMSGrad使用，保存v的历史最大值
 * @param amsgrad [in] 是否使用AMSGrad变体
 * @param maximize [in] 是否最大化目标函数
 * @param executor [in] Op执行器
 */
void MyApplyAdamWV2(
    aclTensor* var,
    aclTensor* m,
    aclTensor* v,
    const aclTensor* grad,
    aclTensor* beta1_power,
    aclTensor* beta2_power,
    const aclTensor* lr,
    const aclTensor* weight_decay,
    const aclTensor* beta1,
    const aclTensor* beta2,
    const aclTensor* epsilon,
    aclTensor* max_grad_norm,
    bool amsgrad,
    bool maximize,
    aclOpExecutor* executor);
}

#endif // OP_API_INC_LEVEL0_OP_MY_APPLY_ADAM_W_V2_H_
