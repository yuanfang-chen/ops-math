#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
import torch
import numpy as np

from atk.configs.dataset_config import InputDataset
from atk.configs.results_config import TaskResult
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi
from atk.tasks.dataset.base_dataset import OpsDataset


def deepnorm_golden(x, gx, gamma, beta, alpha=0.3, epsilon=1e-6):
    """
    DeepNorm 算子的 golden 计算

    数学公式：
    步骤1: 计算融合输入
        x'_i = alpha * x_i + gx_i

    步骤2: 计算均值（在归约维度上）
        mean = (1/n) * sum(x'_i)

    步骤3: 计算方差和逆标准差
        var = (1/n) * sum((x'_i - mean)^2)
        rstd = sqrt(var + epsilon)

    步骤4: 计算归一化输出
        y = ((x' - mean) / rstd) * gamma + beta

    参数说明：
    - x: 输入张量
    - gx: 残差张量（与 x 同 shape）
    - gamma: 缩放参数（形状对应归约维度）
    - beta: 平移参数（与 gamma 同 shape）
    - alpha: 融合系数（默认 0.3）
    - epsilon: 数值稳定性参数（默认 1e-6）

    返回：
    - mean: 均值张量
    - rstd: 逆标准差张量
    - y: 归一化输出张量
    """
    # 步骤1: 计算融合输入 x' = alpha * x + gx
    x_fused = alpha * x + gx

    # 确定归约维度：beta/gamma 的形状中不为 1 的维度
    # 需要将 beta 广播到 x 的形状，然后确定归约维度
    x_shape = x.shape
    gamma_shape = gamma.shape

    # 确定归约轴：gamma 的维度数应该与 x 相同，归约轴是 gamma 的 dim > 1 的位置
    # 但在 golden 计算中，我们需要在归约维度上进行 reduce
    # 根据设计文档，归约维度由 beta/gamma 的形状决定

    # 计算归约轴：gamma 的形状中不为 1 的维度
    # 注意：gamma 的 rank 可能小于 x 的 rank，需要从右边对齐
    # 例如：x=[2,3,4,5], gamma=[4,5]，则归约轴为 [2,3]（最后两个维度）

    # 计算归约轴
    num_dims = len(x_shape)
    num_gamma_dims = len(gamma_shape)

    # 从右边对齐，确定归约轴
    reduce_axes = []
    for i in range(num_gamma_dims):
        gamma_idx = num_gamma_dims - 1 - i
        x_idx = num_dims - 1 - i
        if gamma_shape[gamma_idx] > 1:
            reduce_axes.append(x_idx)

    reduce_axes = sorted(reduce_axes, reverse=True)  # 从高维到低维

    # 步骤2: 计算均值 mean = (1/n) * sum(x')
    mean = torch.mean(x_fused, dim=reduce_axes, keepdim=True)

    # 步骤3: 计算方差和逆标准差
    # var = (1/n) * sum((x' - mean)^2)
    var = torch.mean((x_fused - mean) ** 2, dim=reduce_axes, keepdim=True)
    # rstd = sqrt(var + epsilon)
    rstd = torch.sqrt(var + epsilon)

    # 步骤4: 计算归一化输出
    # y = ((x' - mean) / rstd) * gamma + beta
    y = ((x_fused - mean) / rstd) * gamma + beta

    return mean, rstd, y


@register("ascend_method_torch_deepnorm")
class MethodTorchDeepnormApi(BaseApi):
    def __init__(self, task_result: TaskResult):
        super(MethodTorchDeepnormApi, self).__init__(task_result)
        OpsDataset.seed_everything()
        self.change_flag = None

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        # 获取输入参数
        x = input_data.kwargs['x']
        gx = input_data.kwargs['gx']
        gamma = input_data.kwargs['gamma']
        beta = input_data.kwargs['beta']
        alpha = input_data.kwargs.get('alpha', 0.3)
        epsilon = input_data.kwargs.get('epsilon', 1e-6)

        # 调用 golden 计算
        mean, rstd, y = deepnorm_golden(x, gx, gamma, beta, alpha, epsilon)

        # 返回结果（按照输出顺序：mean, rstd, y）
        return [mean, rstd, y]


@register("aclnn_deepnorm")
class DeepnormAclnnApi(AclnnBaseApi):
    def __call__(self):
        super().__call__()

    def init_by_input_data(self, input_data: InputDataset):
        input_args, output_packages = super().init_by_input_data(input_data)

        # DeepNorm 有 4 个输入（x, gx, gamma, beta）和 3 个输出（mean, rstd, y）
        # 不需要特殊处理，保持默认逻辑

        return input_args, output_packages

    def after_call(self, output_packages):
        output = []
        for output_pack in output_packages:
            output.append(self.acl_tensor_to_torch(output_pack))

        return output
