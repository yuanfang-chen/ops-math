#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# This program is free software, you can redistribute it and/or modify it.
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
# BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import sys
import os
import numpy as np
import re

try:
    from ml_dtypes import bfloat16
    BF16_DTYPE = bfloat16
    BF16_AVAILABLE = True
except ImportError:
    BF16_DTYPE = None
    BF16_AVAILABLE = False


def parse_str_to_shape_list(shape_str):
    shape_str = shape_str.strip('(').strip(')')
    shape_list = [int(x) for x in shape_str.split(",")]
    return np.array(shape_list)


def my_apply_adamw_reference(var, grad, exp_avg, exp_avg_sq, 
                              lr=1e-3, beta1=0.9, beta2=0.999, 
                              eps=1e-8, weight_decay=1e-2, step=100):
    """
    AdamW 优化器参考实现（PyTorch 风格）
    
    Args:
        var: 参数张量
        grad: 梯度张量
        exp_avg: 一阶动量
        exp_avg_sq: 二阶动量
        lr: 学习率
        beta1: 一阶动量系数
        beta2: 二阶动量系数
        eps: 数值稳定性项
        weight_decay: 权重衰减
        step: 当前步数
    
    Returns:
        var_out, exp_avg_out, exp_avg_sq_out
    """
    # 转换为 FP32 进行计算（保证精度）
    var_f32 = var.astype(np.float32)
    grad_f32 = grad.astype(np.float32)
    exp_avg_f32 = exp_avg.astype(np.float32)
    exp_avg_sq_f32 = exp_avg_sq.astype(np.float32)
    
    # Step 1: 权重衰减（解耦机制）
    # var = var - lr * weight_decay * var
    var_f32 = var_f32 - lr * weight_decay * var_f32
    
    # Step 2: 动量更新
    # exp_avg = beta1 * exp_avg + (1 - beta1) * grad
    exp_avg_f32 = beta1 * exp_avg_f32 + (1 - beta1) * grad_f32
    
    # exp_avg_sq = beta2 * exp_avg_sq + (1 - beta2) * grad^2
    exp_avg_sq_f32 = beta2 * exp_avg_sq_f32 + (1 - beta2) * (grad_f32 ** 2)
    
    # Step 3: 偏差修正
    bias_correction1 = 1 - beta1 ** step
    bias_correction2 = 1 - beta2 ** step
    step_size = lr / bias_correction1
    
    # exp_avg_sq_hat = exp_avg_sq / bias_correction2
    exp_avg_sq_hat = exp_avg_sq_f32 / bias_correction2
    
    # Step 4: 参数更新
    # var = var - step_size * exp_avg / (sqrt(exp_avg_sq_hat) + eps)
    var_f32 = var_f32 - step_size * exp_avg_f32 / (np.sqrt(exp_avg_sq_hat) + eps)
    
    # 转换回原类型
    var_out = var_f32.astype(var.dtype)
    exp_avg_out = exp_avg_f32.astype(exp_avg.dtype)
    exp_avg_sq_out = exp_avg_sq_f32.astype(exp_avg_sq.dtype)
    
    return var_out, exp_avg_out, exp_avg_sq_out


def gen_data_and_golden(shape_str, d_type="float32"):
    if d_type == "float32":
        np_type = np.float32
    elif d_type == "float16":
        np_type = np.float16
    elif d_type == "bfloat16":
        if BF16_AVAILABLE:
            np_type = BF16_DTYPE
        else:
            raise RuntimeError("bfloat16 requires ml_dtypes package")
    else:
        raise ValueError(f"Unsupported dtype: {d_type}")
    shape = parse_str_to_shape_list(shape_str)
    size = int(np.prod(shape))
    
    # 生成随机输入数据
    var = np.random.randn(size).reshape(shape).astype(np_type)
    grad = np.random.randn(size).reshape(shape).astype(np_type)
    exp_avg = np.zeros(shape, dtype=np_type)
    exp_avg_sq = np.zeros(shape, dtype=np_type)
    
    # AdamW 参数
    lr = 1e-3
    beta1 = 0.9
    beta2 = 0.999
    eps = 1e-8
    weight_decay = 1e-2
    step = 100
    
    # 计算参考结果
    var_out, exp_avg_out, exp_avg_sq_out = my_apply_adamw_reference(
        var, grad, exp_avg, exp_avg_sq,
        lr, beta1, beta2, eps, weight_decay, step
    )
    
    # 保存输入数据（4个输入张量拼接）
    input_data = np.concatenate([
        var.flatten(),
        grad.flatten(),
        exp_avg.flatten(),
        exp_avg_sq.flatten()
    ])
    input_data.astype(np_type).tofile(f"{d_type}_input_my_apply_adamw.bin")
    
    # 保存 golden 数据（3个输出张量拼接）
    golden_data = np.concatenate([
        var_out.flatten(),
        exp_avg_out.flatten(),
        exp_avg_sq_out.flatten()
    ])
    golden_data.astype(np_type).tofile(f"{d_type}_golden_my_apply_adamw.bin")
    
    print(f"Generated data for shape {shape}, dtype {d_type}")
    print(f"  Input size: {input_data.nbytes} bytes")
    print(f"  Golden size: {golden_data.nbytes} bytes")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python3 gen_data.py <shape> <dtype>")
        print("Example: python3 gen_data.py '(32, 4, 4, 4)' 'float32'")
        exit(1)
    # 清理bin文件
    os.system("rm -rf *.bin")
    gen_data_and_golden(sys.argv[1], sys.argv[2])
