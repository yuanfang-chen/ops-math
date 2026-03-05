/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2024-2026. All rights reserved.
 */

#ifndef OP_API_INC_LEVEL0_OP_APPLY_ADAM_W_V2_OP_H_
#define OP_API_INC_LEVEL0_OP_APPLY_ADAM_W_V2_OP_H_

#include "opdev/op_executor.h"

namespace l0op {

/**
 * @brief ApplyAdamWV2 算子 L0 接口
 *
 * @param var [IN/OUT] 模型参数张量，支持 FP16/BF16/FP32
 * @param m [IN/OUT] 一阶动量张量，形状和数据类型与 var 相同
 * @param v [IN/OUT] 二阶动量张量，形状和数据类型与 var 相同
 * @param grad [IN] 梯度张量，形状和数据类型与 var 相同
 * @param lr [IN] 学习率，标量张量，形状为 [1]
 * @param beta1 [IN] 一阶动量衰减系数，标量张量，形状为 [1]
 * @param beta2 [IN] 二阶动量衰减系数，标量张量，形状为 [1]
 * @param eps [IN] 数值稳定性项，标量张量，形状为 [1]
 * @param weight_decay [IN] 权重衰减系数，标量张量，形状为 [1]
 * @param beta1_power [IN] beta1 的 t 次方，标量张量，形状为 [1]
 * @param beta2_power [IN] beta2 的 t 次方，标量张量，形状为 [1]
 * @param executor [IN] 算子执行器
 *
 * @return 更新后的 var 张量（原地更新）
 */
const aclTensor* ApplyAdamWV2(const aclTensor* var, const aclTensor* m, const aclTensor* v,
                               const aclTensor* grad, const aclTensor* lr, const aclTensor* beta1,
                               const aclTensor* beta2, const aclTensor* eps, const aclTensor* weight_decay,
                               const aclTensor* beta1_power, const aclTensor* beta2_power,
                               aclOpExecutor* executor);

} // namespace l0op

#endif // OP_API_INC_LEVEL0_OP_APPLY_ADAM_W_V2_OP_H_
