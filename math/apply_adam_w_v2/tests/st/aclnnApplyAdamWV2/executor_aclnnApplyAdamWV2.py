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
import math
from atk.configs.dataset_config import InputDataset
from atk.configs.results_config import TaskResult
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi
from atk.tasks.dataset.base_dataset import OpsDataset


def adamw_golden(var, m, v, grad, beta1_power, beta2_power, lr, weight_decay, beta1, beta2, eps, amsgrad, maximize, max_grad_norm=None):
    if maximize:
        grad = -grad
    
    m_out = beta1 * m + (1 - beta1) * grad
    v_out = beta2 * v + (1 - beta2) * grad * grad
    
    if amsgrad and max_grad_norm is not None:
        v_out = torch.maximum(v_out, max_grad_norm)
    
    bias_correction1 = 1 - beta1_power
    bias_correction2 = 1 - beta2_power
    
    step_size = lr / bias_correction1
    bias_correction2_sqrt = math.sqrt(bias_correction2)
    
    if amsgrad:
        denom = torch.sqrt(v_out) / bias_correction2_sqrt + eps
    else:
        denom = torch.sqrt(v_out) / bias_correction2_sqrt + eps
    
    var_out = var - step_size * m_out / denom
    var_out = var_out - lr * weight_decay * var
    
    return var_out, m_out, v_out


@register("ascend_method_torch_adamw_v2")
class MethodTorchAdamWV2Api(BaseApi):
    def __init__(self, task_result: TaskResult):
        super(MethodTorchAdamWV2Api, self).__init__(task_result)
        OpsDataset.seed_everything()

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        var = input_data.kwargs["varRef"].clone()
        m = input_data.kwargs["mRef"].clone()
        v = input_data.kwargs["vRef"].clone()
        beta1_power = input_data.kwargs["beta1Power"].item()
        beta2_power = input_data.kwargs["beta2Power"].item()
        lr = input_data.kwargs["lr"].item()
        weight_decay = input_data.kwargs["weightDecay"].item()
        beta1 = input_data.kwargs["beta1"].item()
        beta2 = input_data.kwargs["beta2"].item()
        eps = input_data.kwargs["eps"].item()
        grad = input_data.kwargs["grad"]
        max_grad_norm = input_data.kwargs.get("maxGradNorm", None)
        amsgrad = input_data.kwargs.get("amsgrad", False)
        maximize = input_data.kwargs.get("maximize", False)

        if self.device == "gpu":
            device = f"cuda:{self.device_id}"
        elif self.device == "npu":
            device = f"{self.device}:{self.device_id}"
        else:
            device = "cpu"

        var = var.to(device)
        m = m.to(device)
        v = v.to(device)
        grad = grad.to(device)
        if max_grad_norm is not None:
            max_grad_norm = max_grad_norm.to(device)

        var_out, m_out, v_out = adamw_golden(
            var, m, v, grad, beta1_power, beta2_power, lr, weight_decay,
            beta1, beta2, eps, amsgrad, maximize, max_grad_norm
        )

        return var_out, m_out, v_out


@register("aclnn_apply_adam_w_v2")
class ApplyAdamWV2AclnnApi(AclnnBaseApi):
    def __call__(self):
        super().__call__()

    def init_by_input_data(self, input_data: InputDataset):
        input_args, output_packages = super().init_by_input_data(input_data)
        
        amsgrad = input_data.kwargs.get("amsgrad", False)
        maximize = input_data.kwargs.get("maximize", False)
        input_args.append(amsgrad)
        input_args.append(maximize)
        
        output_packages[:] = [input_args[0], input_args[1], input_args[2]]
        return input_args, output_packages

    def after_call(self, output_packages):
        output = []
        for output_pack in output_packages:
            output.append(self.acl_tensor_to_torch(output_pack))
        return output