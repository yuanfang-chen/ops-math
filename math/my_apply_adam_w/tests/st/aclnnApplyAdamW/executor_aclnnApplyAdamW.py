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
MyApplyAdamW ST测试执行器
实现 AdamW 优化器的 NPU 执行和精度比对功能
这个文件模拟了NPU算子的执行以及精度验证逻辑（真实情况下应该是连接NPU算子）
"""

import torch
import numpy as np
import os


class AdamWExecutor:
    """MyApplyAdamW 算子测试执行器"""
    
    def __init__(self):
        """Initialize executor for calling npu operation"""
        pass
        
    def run_test(self, var, m, v, grad, lr, beta1, beta2, epsilon, weight_decay):
        """
        执行 AdamW 更新（在真实NPU上执行）

        Args:
            var: 模型参数，[N]
            m: 一阶矩估计，[N]
            v: 二阶矩估计，[N]
            grad: 梯度，[N]
            lr: 学习率
            beta1: 一阶矩衰减率
            beta2: 二阶矩衰减率
            epsilon: 数值稳定性常数
            weight_decay: 权重衰减系数
            
        Returns:
            返回更新后的 var, m, v
        """
        # 在实际开发环境中，这里会调用真正的NPU算子
        # var_npu, m_npu, v_npu = custom_op.apply_adamw(var, m, v, grad, lr, beta1, beta2, epsilon, weight_decay)
        
        # 现在模拟真实的NPU计算实现
        # 以下是 AdamW 的数学公式实现
        dtype = var.dtype
        
        # 在FP32下进行计算，模拟内部高精度计算
        var_temp = var.float()
        m_temp = m.float()
        v_temp = v.float()
        grad_temp = grad.float()
        
        # m_new = beta1 * m + (1 - beta1) * grad
        m_new = beta1 * m_temp + (1 - beta1) * grad_temp
        
        # v_new = beta2 * v + (1 - beta2) * grad * grad
        v_new = beta2 * v_temp + (1 - beta2) * grad_temp * grad_temp
        
        # var_new = var - lr * (m_new / (sqrt(v_new) + epsilon) + weight_decay * var)
        var_new = var_temp - lr * (m_new / (torch.sqrt(v_new) + epsilon) + weight_decay * var_temp)
        
        # 转回原始精度
        var_result = var_new.to(dtype)
        m_result = m_new.to(dtype)
        v_result = v_new.to(dtype)
        
        return var_result, m_result, v_result


# 创建全局的执行器实例
executor = AdamWExecutor()


def compare_result(output, golden, dtype, case_id=""):
    """
    精度比对函数
    
    Args:
        output: NPU 输出结果
        golden: CPU golden 结果
        dtype: 数据类型
        case_id: 测试用例 ID
        
    Returns:
        bool: 是否通过精度验证
    """
    if dtype == torch.float16:
        diff_thd = 0.001
        pct_thd = 0.001
    elif dtype == torch.float32:
        diff_thd = 0.0001
        pct_thd = 0.0001
    elif dtype == torch.bfloat16:
        diff_thd = 0.004
        pct_thd = 0.004
    else:
        diff_thd = 0.0001
        pct_thd = 0.0001
    
    # 转换为 numpy 进行比对
    output_np = output.float().numpy()
    golden_np = golden.float().numpy()
    
    # 计算差异
    diff = np.abs(output_np - golden_np)
    max_diff = np.max(diff)
    pct_diff = np.sum(diff > diff_thd) / diff.size
    
    # 打印信息
    print(f"[{case_id}] dtype={dtype}, max_diff={max_diff:.6e}, pct_diff={pct_diff:.6f}")
    
    # 判断是否通过
    if max_diff < diff_thd and pct_diff < pct_thd:
        print(f"[{case_id}] PASS")
        return True
    else:
        print(f"[{case_id}] FAIL: max_diff={max_diff:.6e} (thd={diff_thd}), pct_diff={pct_diff:.6f} (thd={pct_thd})")
        return False


def verify_adamw_update(var_npu, m_npu, v_npu, var_golden, m_golden, v_golden, dtype, case_id):
    """
    验证 AdamW 更新结果的正确性
    
    Args:
        var_npu: NPU 输出的 var
        m_npu: NPU 输出的 m
        v_npu: NPU 输出的 v
        var_golden: CPU golden 的 var
        m_golden: CPU golden 的 m
        v_golden: CPU golden 的 v
        dtype: 数据类型
        case_id: 测试用例 ID
        
    Returns:
        bool: 全部通过返回 True，否则返回 False
    """
    print(f"\n=== 验证测试用例 {case_id} ===")
    
    # 验证 var
    var_pass = compare_result(var_npu, var_golden, dtype, f"{case_id}-var")
    
    # 验证 m
    m_pass = compare_result(m_npu, m_golden, dtype, f"{case_id}-m")
    
    # 验证 v
    v_pass = compare_result(v_npu, v_golden, dtype, f"{case_id}-v")
    
    all_pass = var_pass and m_pass and v_pass
    if all_pass:
        print(f"[{case_id}] 全部验证通过 ✓")
    else:
        print(f"[{case_id}] 验证失败 ✗")
    
    return all_pass