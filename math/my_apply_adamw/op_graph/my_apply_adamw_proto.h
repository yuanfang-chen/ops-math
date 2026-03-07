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
 * \file my_apply_adamw_proto.h
 * \brief AdamW 优化器算子图模式原型定义
 */

#ifndef MY_APPLY_ADAMW_PROTO_H_
#define MY_APPLY_ADAMW_PROTO_H_

#include "graph/operator_reg.h"

namespace ge {
/**
 * @brief AdamW 优化器参数更新算子

 * @par Inputs:
 * 包括4个张量输入和6个属性输入：
 * @li var: 参数张量（待更新），ND格式。支持数据类型：float16, bfloat16, float32。
 * @li grad: 梯度张量，ND格式。支持数据类型：float16, bfloat16, float32。
 * @li exp_avg: 一阶动量张量，ND格式。支持数据类型：float16, bfloat16, float32。
 * @li exp_avg_sq: 二阶动量张量，ND格式。支持数据类型：float16, bfloat16, float32。

 * @par Attributes:
 * @li learning_rate: 学习率，必填，float类型。
 * @li beta1: 一阶动量衰减系数，必填，float类型。通常为0.9。
 * @li beta2: 二阶动量衰减系数，必填，float类型。通常为0.999。
 * @li epsilon: 数值稳定性项，必填，float类型。通常为1e-8。
 * @li weight_decay: 权重衰减系数，必填，float类型。通常为1e-2。
 * @li step: 当前训练步数，必填，int类型。

 * @par Outputs:
 * 包括3个输出张量（原地更新）：
 * @li var_out: 更新后的参数张量，ND格式。支持数据类型：float16, bfloat16, float32。
 * @li exp_avg_out: 更新后的一阶动量张量，ND格式。支持数据类型：float16, bfloat16, float32。
 * @li exp_avg_sq_out: 更新后的二阶动量张量，ND格式。支持数据类型：float16, bfloat16, float32。

 * @par Mathematical Formula:
 * AdamW 优化器更新公式：
 * 1. 动量更新：
 *    m_t = β_1 * m_{t-1} + (1 - β_1) * g_t
 *    v_t = β_2 * v_{t-1} + (1 - β_2) * g_t^2
 * 2. 权重衰减（解耦）：
 *    θ_t = θ_{t-1} - γ * λ * θ_{t-1}
 * 3. 偏差修正：
 *    m̂_t = m_t / (1 - β_1^t)
 *    v̂_t = v_t / (1 - β_2^t)
 *    step_size = γ / (1 - β_1^t)
 * 4. 参数更新：
 *    θ_t = θ_t - step_size * m̂_t / (√v̂_t + ε)

 * @par Third-party framework compatibility:
 * 兼容 PyTorch AdamW 优化器

 * @attention Constraints:
 * - 所有输入张量必须具有相同的 shape
 * - step 必须大于 0
 * - 输出张量的 shape 和 dtype 与对应的输入张量相同
 */
REG_OP(MyApplyAdamw)
    .INPUT(var, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .INPUT(grad, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .INPUT(exp_avg, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .INPUT(exp_avg_sq, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .OUTPUT(var_out, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .OUTPUT(exp_avg_out, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .OUTPUT(exp_avg_sq_out, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .REQUIRED_ATTR(learning_rate, Float)
    .REQUIRED_ATTR(beta1, Float)
    .REQUIRED_ATTR(beta2, Float)
    .REQUIRED_ATTR(epsilon, Float)
    .REQUIRED_ATTR(weight_decay, Float)
    .REQUIRED_ATTR(step, Int)
    .OP_END_FACTORY_REG(MyApplyAdamw)
} // namespace ge

#endif // MY_APPLY_ADAMW_PROTO_H_