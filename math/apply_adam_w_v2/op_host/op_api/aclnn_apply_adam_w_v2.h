/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2024-2026. All rights reserved.
 */

#ifndef ACLNN_APPLY_ADAM_W_V2_H
#define ACLNN_APPLY_ADAM_W_V2_H

#include "aclnn_base.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief 获取 aclnnApplyAdamWV2 算子所需的 workspace 大小
 *
 * @param var [IN] 模型参数张量，支持 FP16/BF16/FP32
 * @param m [IN] 一阶动量张量，形状和数据类型与 var 相同
 * @param v [IN] 二阶动量张量，形状和数据类型与 var 相同
 * @param grad [IN] 梯度张量，形状和数据类型与 var 相同
 * @param lr [IN] 学习率，标量张量，形状为 [1]
 * @param beta1 [IN] 一阶动量衰减系数，标量张量，形状为 [1]
 * @param beta2 [IN] 二阶动量衰减系数，标量张量，形状为 [1]
 * @param eps [IN] 数值稳定性项，标量张量，形状为 [1]
 * @param weight_decay [IN] 权重衰减系数，标量张量，形状为 [1]
 * @param beta1_power [IN] beta1 的 t 次方，标量张量，形状为 [1]
 * @param beta2_power [IN] beta2 的 t 次方，标量张量，形状为 [1]
 * @param workspaceSize [OUT] 返回所需的 workspace 大小
 * @param executor [OUT] 返回算子执行器
 *
 * @return ACLNN_SUCCESS 成功
 * @return ACLNN_ERR_PARAM_INVALID 参数无效
 * @return ACLNN_ERR_INNER_PARAM 内部参数错误
 */
aclnnStatus aclnnApplyAdamWV2GetWorkspaceSize(const aclTensor* var,
                                               const aclTensor* m,
                                               const aclTensor* v,
                                               const aclTensor* grad,
                                               const aclTensor* lr,
                                               const aclTensor* beta1,
                                               const aclTensor* beta2,
                                               const aclTensor* eps,
                                               const aclTensor* weight_decay,
                                               const aclTensor* beta1_power,
                                               const aclTensor* beta2_power,
                                               uint64_t* workspaceSize,
                                               aclOpExecutor** executor);

/**
 * @brief 执行 ApplyAdamWV2 算子
 *
 * @param workspace [IN] workspace 内存，由 GetWorkspaceSize 获取大小
 * @param executor [IN] 算子执行器，由 GetWorkspaceSize 获取
 *
 * @return ACLNN_SUCCESS 成功
 * @return ACLNN_ERR_PARAM_INVALID 参数无效
 * @return ACLNN_ERR_INNER_PARAM 内部参数错误
 * @return ACLNN_ERR_EXEC 失败
 */
aclnnStatus aclnnApplyAdamWV2(void* workspace, aclOpExecutor* executor);

#ifdef __cplusplus
}
#endif

#endif // ACLNN_APPLY_ADAM_W_V2_H
