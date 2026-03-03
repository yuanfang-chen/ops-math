#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""
MyApplyAdamW Golden 数据生成器
提供 NumPy 和 PyTorch 实现的 AdamW 优化器 golden 计算
用于 ST 测试的精度验证
"""

import numpy as np
import torch
from typing import Tuple, Union


def adamw_golden_numpy(
    var: np.ndarray,
    m: np.ndarray,
    v: np.ndarray,
    grad: np.ndarray,
    lr: float,
    beta1: float,
    beta2: float,
    epsilon: float,
    weight_decay: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    NumPy 实现的 AdamW golden 计算
    
    数学公式：
        m_new = beta1 * m + (1 - beta1) * grad
        v_new = beta2 * v + (1 - beta2) * grad^2
        var_new = var - lr * (m_new / (sqrt(v_new) + epsilon) + weight_decay * var)
    
    Args:
        var: 模型参数，shape [N]
        m: 一阶矩估计，shape [N]
        v: 二阶矩估计，shape [N]
        grad: 梯度，shape [N]
        lr: 学习率
        beta1: 一阶矩衰减率
        beta2: 二阶矩衰减率
        epsilon: 数值稳定性常数
        weight_decay: 权重衰减系数
        
    Returns:
        (var_new, m_new, v_new): 更新后的参数元组
    """
    # 一阶矩更新
    m_new = beta1 * m + (1 - beta1) * grad
    
    # 二阶矩更新
    v_new = beta2 * v + (1 - beta2) * grad * grad
    
    # 参数更新
    var_new = var - lr * (m_new / (np.sqrt(v_new) + epsilon) + weight_decay * var)
    
    return var_new, m_new, v_new


def adamw_golden_torch(
    var: torch.Tensor,
    m: torch.Tensor,
    v: torch.Tensor,
    grad: torch.Tensor,
    lr: float,
    beta1: float,
    beta2: float,
    epsilon: float,
    weight_decay: float
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    PyTorch 实现的 AdamW golden 计算
    
    内部使用 fp32 进行计算以保证精度
    
    Args:
        var: 模型参数，shape [N]
        m: 一阶矩估计，shape [N]
        v: 二阶矩估计，shape [N]
        grad: 梯度，shape [N]
        lr: 学习率
        beta1: 一阶矩衰减率
        beta2: 二阶矩衰减率
        epsilon: 数值稳定性常数
        weight_decay: 权重衰减系数
        
    Returns:
        (var_new, m_new, v_new): 更新后的参数元组，数据类型与输入一致
    """
    # 保存原始数据类型
    dtype = var.dtype
    
    # 转换为 fp32 进行计算
    var_fp32 = var.float()
    m_fp32 = m.float()
    v_fp32 = v.float()
    grad_fp32 = grad.float()
    
    # 一阶矩更新
    m_new = beta1 * m_fp32 + (1 - beta1) * grad_fp32
    
    # 二阶矩更新
    v_new = beta2 * v_fp32 + (1 - beta2) * grad_fp32 * grad_fp32
    
    # 参数更新
    var_new = var_fp32 - lr * (m_new / (torch.sqrt(v_new) + epsilon) + weight_decay * var_fp32)
    
    # 转换回原始数据类型
    return var_new.to(dtype), m_new.to(dtype), v_new.to(dtype)


def compare_result(
    output: Union[np.ndarray, torch.Tensor],
    golden: Union[np.ndarray, torch.Tensor],
    dtype: str,
    case_id: str = "",
    verbose: bool = True
) -> Tuple[bool, float, float]:
    """
    精度比对函数
    
    Args:
        output: NPU 输出结果
        golden: CPU golden 结果
        dtype: 数据类型（"fp16", "fp32", "bf16"）
        case_id: 测试用例 ID
        verbose: 是否打印详细信息
        
    Returns:
        (is_pass, max_diff, pct_diff): 是否通过、最大差异、差异比例
    """
    # 确定精度阈值
    if dtype == "fp16":
        diff_thd = 0.001
        pct_thd = 0.001
    elif dtype == "fp32":
        diff_thd = 0.0001
        pct_thd = 0.0001
    elif dtype == "bf16":
        diff_thd = 0.004
        pct_thd = 0.004
    else:
        diff_thd = 0.0001
        pct_thd = 0.0001
    
    # 转换为 numpy
    if isinstance(output, torch.Tensor):
        output_np = output.float().cpu().numpy()
    else:
        output_np = output.astype(np.float32)
    
    if isinstance(golden, torch.Tensor):
        golden_np = golden.float().cpu().numpy()
    else:
        golden_np = golden.astype(np.float32)
    
    # 计算差异
    diff = np.abs(output_np - golden_np)
    max_diff = float(np.max(diff))
    pct_diff = float(np.sum(diff > diff_thd) / diff.size)
    
    # 判断是否通过
    is_pass = (max_diff < diff_thd) and (pct_diff < pct_thd)
    
    if verbose:
        status = "PASS" if is_pass else "FAIL"
        print(f"[{case_id}] {status}: dtype={dtype}, max_diff={max_diff:.6e}, pct_diff={pct_diff:.6f}")
        if not is_pass:
            print(f"  阈值: diff_thd={diff_thd}, pct_thd={pct_thd}")
    
    return is_pass, max_diff, pct_diff


def generate_test_data(
    shape: list,
    dtype: str,
    seed: int = 42
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    生成测试数据
    
    Args:
        shape: 张量形状
        dtype: 数据类型
        seed: 随机种子
        
    Returns:
        (var, m, v, grad): 测试张量元组
    """
    torch.manual_seed(seed)
    
    # 映射数据类型
    torch_dtype = {
        "fp32": torch.float32,
        "fp16": torch.float16,
        "bf16": torch.bfloat16
    }.get(dtype, torch.float32)
    
    # 生成随机数据
    var = torch.randn(shape, dtype=torch_dtype) * 0.5
    m = torch.randn(shape, dtype=torch_dtype) * 0.3
    v = torch.abs(torch.randn(shape, dtype=torch_dtype)) * 0.1 + 0.01  # v 应为正
    grad = torch.randn(shape, dtype=torch_dtype) * 0.1
    
    return var, m, v, grad


class TestConfig:
    """测试配置"""
    # L0 级别用例配置（Phase 1）
    L0_TEST_CASES = [
        {"id": "L0-001", "shape": [1024], "dtype": "fp32", "params": {"lr": 0.01, "beta1": 0.9, "beta2": 0.999, "epsilon": 1e-8, "weight_decay": 0.01}},
        {"id": "L0-002", "shape": [1024], "dtype": "fp16", "params": {"lr": 0.01, "beta1": 0.9, "beta2": 0.999, "epsilon": 1e-8, "weight_decay": 0.01}},
        {"id": "L0-003", "shape": [1024], "dtype": "bf16", "params": {"lr": 0.01, "beta1": 0.9, "beta2": 0.999, "epsilon": 1e-8, "weight_decay": 0.01}},
        {"id": "L0-004", "shape": [32, 32], "dtype": "fp32", "params": {"lr": 0.01, "beta1": 0.9, "beta2": 0.999, "epsilon": 1e-8, "weight_decay": 0.01}},
        {"id": "L0-005", "shape": [16, 16, 16], "dtype": "fp32", "params": {"lr": 0.01, "beta1": 0.9, "beta2": 0.999, "epsilon": 1e-8, "weight_decay": 0.01}},
        {"id": "L0-006", "shape": [64], "dtype": "fp32", "params": {"lr": 0.01, "beta1": 0.9, "beta2": 0.999, "epsilon": 1e-8, "weight_decay": 0.01}},
        {"id": "L0-007", "shape": [4096, 1024], "dtype": "fp32", "params": {"lr": 0.01, "beta1": 0.9, "beta2": 0.999, "epsilon": 1e-8, "weight_decay": 0.01}},
        {"id": "L0-008", "shape": [1024], "dtype": "fp32", "params": {"lr": 0.001, "beta1": 0.9, "beta2": 0.999, "epsilon": 1e-8, "weight_decay": 0.01}},
        {"id": "L0-009", "shape": [1024], "dtype": "fp32", "params": {"lr": 0.01, "beta1": 0.8, "beta2": 0.99, "epsilon": 1e-8, "weight_decay": 0.01}},
        {"id": "L0-010", "shape": [1024], "dtype": "fp32", "params": {"lr": 0.01, "beta1": 0.9, "beta2": 0.999, "epsilon": 1e-8, "weight_decay": 0.1}},
    ]


if __name__ == "__main__":
    # 简单测试 golden 实现
    print("=" * 60)
    print("MyApplyAdamW Golden 实现测试")
    print("=" * 60)
    
    # 测试用例
    for case in TestConfig.L0_TEST_CASES[:3]:  # 只测试前 3 个
        print(f"\n测试用例 {case['id']}")
        print(f"  Shape: {case['shape']}, dtype: {case['dtype']}")
        print(f"  Params: {case['params']}")
        
        # 生成测试数据
        var, m, v, grad = generate_test_data(case['shape'], case['dtype'])
        
        # 计算 golden
        var_golden, m_golden, v_golden = adamw_golden_torch(
            var, m, v, grad, **case['params']
        )
        
        print(f"  var: mean={var_golden.mean():.6f}, std={var_golden.std():.6f}")
        print(f"  m: mean={m_golden.mean():.6f}, std={m_golden.std():.6f}")
        print(f"  v: mean={v_golden.mean():.6f}, std={v_golden.std():.6f}")
    
    print("\n" + "=" * 60)
    print("Golden 实现测试完成")
    print("=" * 60)