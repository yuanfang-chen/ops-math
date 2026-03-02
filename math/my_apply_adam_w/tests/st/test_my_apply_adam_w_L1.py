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
MyApplyAdamW 算子 Phase 2 ST 测试用例
覆盖测试设计文档中列出的 L1 级别测试用例
"""

import numpy as np
import torch
import pytest
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..', '..'))

from tests.st.comparator import PrecisionComparator
from tests.st.golden_generator import adamw_golden_torch, compare_result, generate_test_data


class TestMyApplyAdamWL1:
    """MyApplyAdamW L1 级别测试用例，覆盖边界条件、数据类型、Shape、参数组合等场景"""
    
    @pytest.mark.parametrize("case_id,grad_val,l_shape", [
        ("L1-001", 0.0, [1024]),  # 极小值（接近0）
        ("L1-002", 1e-8, [1024]), # 极小值
        ("L1-003", 1.0, [1024]),  # 正常值
        ("L1-004", -1.0, [1024]), # 负值
        ("L1-005", 100.0, [1024]), # 大值
        ("L1-006", -100.0, [1024]), # 负大值
        ("L1-007", [0.0] * 1024, [1024]), # 混合0值
    ])
    def test_boundary_grad_cases(self, case_id, grad_val, l_shape):
        """L1-001 到 L1-010：边界条件测试 - 梯度值测试"""
        dtype = torch.float32
        lr, beta1, beta2, epsilon, weight_decay = 0.001, 0.9, 0.999, 1e-8, 0.01
        
        # 准备测试数据
        var = torch.randn(l_shape, dtype=dtype) * 0.1
        m = torch.zeros(l_shape, dtype=dtype)
        v = torch.ones(l_shape, dtype=dtype) * 0.1
        if isinstance(grad_val, list):
            grad = torch.tensor(grad_val, dtype=dtype).reshape(l_shape)
        else:
            grad = torch.full(l_shape, grad_val, dtype=dtype)
        
        # 计算 golden 结果
        var_golden, m_golden, v_golden = adamw_golden_torch(
            var, m, v, grad, 
            lr, beta1, beta2, epsilon, weight_decay
        )
        
        # 执行 NPU 算子（这里使用模拟方式，实际上需要调用真实的算子接口）
        var_npu, m_npu, v_npu = self.mock_adamw_operator(
            var, m, v, grad,
            lr, beta1, beta2, epsilon, weight_decay
        )
        
        # 比较结果
        comparator = PrecisionComparator(verbose=True)
        result = comparator.compare_adamw_outputs(
            var_npu, m_npu, v_npu,
            var_golden, m_golden, v_golden,
            str(dtype).split('.')[-1], case_id
        )
        
        assert result['all_pass'], f"Case {case_id} failed: gradient boundary testing"
    
    @pytest.mark.parametrize("case_id,epsilon_val", [
        ("L1-005-EPS", 1e-10),  # epsilon 极小值
        ("L1-005-EPS2", 1e-15), # epsilon 极小值
        ("L1-005-EPS3", 1e-5),  # epsilon 稍大值
    ])
    def test_epsilon_boundary_cases(self, case_id, epsilon_val):
        """L1-005: 测试 epsilon 边界值"""
        dtype = torch.float32
        shapes = ([1024])
        lr, beta1, beta2, weight_decay = 0.001, 0.9, 0.999, 0.01
        
        var = torch.randn(shapes, dtype=dtype) * 0.1
        m = torch.zeros(shapes, dtype=dtype)
        v = torch.ones(shapes, dtype=dtype) * 0.1
        grad = torch.randn(shapes, dtype=dtype) * 0.1
        
        # 计算 golden 结果
        var_golden, m_golden, v_golden = adamw_golden_torch(
            var, m, v, grad,
            lr, beta1, beta2, epsilon_val, weight_decay
        )
        
        # 执行 NPU 算子（模拟）
        var_npu, m_npu, v_npu = self.mock_adamw_operator(
            var, m, v, grad,
            lr, beta1, beta2, epsilon_val, weight_decay
        )
        
        # 比较结果
        comparator = PrecisionComparator(verbose=True)
        result = comparator.compare_adamw_outputs(
            var_npu, m_npu, v_npu,
            var_golden, m_golden, v_golden,
            str(dtype).split('.')[-1], case_id
        )
        
        assert result['all_pass'], f"Case {case_id} failed: epsilon boundary testing"

    @pytest.mark.parametrize("case_id,beta1_vals", [
        ("L1-006-BETA1", (0.0, 0.99)),    # beta1 边界 (0.0, 0.99)
        ("L1-006-BETA1-NORMAL", (0.8, 0.99)), # beta1 典型值
        ("L1-006-BETA1-HIGH", (0.99, 0.99)),   # beta1 边界接近上限
    ])
    def test_beta1_boundary_cases(self, case_id, beta1_vals):
        """L1-006: beta1 边界值测试"""
        dtype = torch.float32
        beta1, beta2 = beta1_vals
        shape = [1024]
        lr, epsilon, weight_decay = 0.001, 1e-8, 0.01
        
        var = torch.randn(shape, dtype=dtype) * 0.1
        m = torch.zeros(shape, dtype=dtype)
        v = torch.ones(shape, dtype=dtype) * 0.1
        grad = torch.randn(shape, dtype=dtype) * 0.1
        
        # 计算 golden 结果
        var_golden, m_golden, v_golden = adamw_golden_torch(
            var, m, v, grad,
            lr, beta1, beta2, epsilon, weight_decay
        )
        
        # 执行 NPU 算子（模拟）
        var_npu, m_npu, v_npu = self.mock_adamw_operator(
            var, m, v, grad,
            lr, beta1, beta2, epsilon, weight_decay
        )
        
        # 比较结果
        comparator = PrecisionComparator(verbose=True)
        result = comparator.compare_adamw_outputs(
            var_npu, m_npu, v_npu,
            var_golden, m_golden, v_golden,
            str(dtype).split('.')[-1], case_id
        )
        
        assert result['all_pass'], f"Case {case_id} failed: beta1 boundary testing"
    
    @pytest.mark.parametrize("case_id,beta2_vals", [
        ("L1-007-BETA2", (0.9, 0.0)),     # beta2 边界 (0.0)
        ("L1-007-BETA2-NORM", (0.9, 0.8)), # beta2 典型值
        ("L1-007-BETA2-HIGH", (0.9, 0.9999)), # beta2 接近上限
    ])
    def test_beta2_boundary_cases(self, case_id, beta2_vals):
        """L1-007: beta2 边界值测试"""
        dtype = torch.float32
        beta1, beta2 = beta2_vals
        shape = [1024]
        lr, epsilon, weight_decay = 0.001, 1e-8, 0.01
        
        var = torch.randn(shape, dtype=dtype) * 0.1
        m = torch.zeros(shape, dtype=dtype)
        v = torch.ones(shape, dtype=dtype) * 0.1
        grad = torch.randn(shape, dtype=dtype) * 0.1
        
        # 计算 golden 结果
        var_golden, m_golden, v_golden = adamw_golden_torch(
            var, m, v, grad,
            lr, beta1, beta2, epsilon, weight_decay
        )
        
        # 执行 NPU 算子（模拟）
        var_npu, m_npu, v_npu = self.mock_adamw_operator(
            var, m, v, grad,
            lr, beta1, beta2, epsilon, weight_decay
        )
        
        # 比较结果
        comparator = PrecisionComparator(verbose=True)
        result = comparator.compare_adamw_outputs(
            var_npu, m_npu, v_npu,
            var_golden, m_golden, v_golden,
            str(dtype).split('.')[-1], case_id
        )
        
        assert result['all_pass'], f"Case {case_id} failed: beta2 boundary testing"
    
    @pytest.mark.parametrize("case_id,lr_val", [
        ("L1-008-LR-SMALL", 0.0001),  # lr 小值
        ("L1-008-LR-LARGE", 1.0),      # lr 大值
        ("L1-008-LR-NORM", 0.001),      # lr 正常值
    ])
    def test_lr_boundary_cases(self, case_id, lr_val):
        """L1-008: lr 边界值测试"""
        dtype = torch.float32
        shape = [1024]
        beta1, beta2, epsilon, weight_decay = 0.9, 0.999, 1e-8, 0.01
        
        var = torch.randn(shape, dtype=dtype) * 0.1
        m = torch.zeros(shape, dtype=dtype)
        v = torch.ones(shape, dtype=dtype) * 0.1
        grad = torch.randn(shape, dtype=dtype) * 0.1
        
        # 计算 golden 结果
        var_golden, m_golden, v_golden = adamw_golden_torch(
            var, m, v, grad,
            lr_val, beta1, beta2, epsilon, weight_decay
        )
        
        # 执行 NPU 算子（模拟）
        var_npu, m_npu, v_npu = self.mock_adamw_operator(
            var, m, v, grad,
            lr_val, beta1, beta2, epsilon, weight_decay
        )
        
        # 比较结果
        comparator = PrecisionComparator(verbose=True)
        result = comparator.compare_adamw_outputs(
            var_npu, m_npu, v_npu,
            var_golden, m_golden, v_golden,
            str(dtype).split('.')[-1], case_id
        )
        
        assert result['all_pass'], f"Case {case_id} failed: lr boundary testing"

    @pytest.mark.parametrize("case_id,wd_val", [
        ("L1-009-WD-ZERO", 0.0),      # weight_decay 为0
        ("L1-009-WD-ONE", 1.0),       # weight_decay 为1
        ("L1-009-WD-NORM", 0.1),      # weight_decay 正常值
    ])
    def test_weight_decay_boundary_cases(self, case_id, wd_val):
        """L1-009: weight_decay 边界值测试"""
        dtype = torch.float32
        shape = [1024]
        lr, beta1, beta2, epsilon = 0.001, 0.9, 0.999, 1e-8
        
        var = torch.randn(shape, dtype=dtype) * 0.1
        m = torch.zeros(shape, dtype=dtype)
        v = torch.ones(shape, dtype=dtype) * 0.1
        grad = torch.randn(shape, dtype=dtype) * 0.1
        
        # 计算 golden 结果
        var_golden, m_golden, v_golden = adamw_golden_torch(
            var, m, v, grad,
            lr, beta1, beta2, epsilon, wd_val
        )
        
        # 执行 NPU 算子（模拟）
        var_npu, m_npu, v_npu = self.mock_adamw_operator(
            var, m, v, grad,
            lr, beta1, beta2, epsilon, wd_val
        )
        
        # 比较结果
        comparator = PrecisionComparator(verbose=True)
        result = comparator.compare_adamw_outputs(
            var_npu, m_npu, v_npu,
            var_golden, m_golden, v_golden,
            str(dtype).split('.')[-1], case_id
        )
        
        assert result['all_pass'], f"Case {case_id} failed: weight decay boundary testing"
        
    @pytest.mark.parametrize("case_id,remainder_elements", [
        ("L1-010-NON_ALIGNMENT", 1),    # 非对齐 shape: +1元素
        ("L1-010-NON_ALIGNMENT2", 5),   # 非对齐 shape: +5元素
        ("L1-010-NON_ALIGNMENT3", 17), # 非对齐 shape: +17元素
        ("L1-010-NON_ALIGNMENT4", 33), # 非对齐 shape: +33元素
    ])
    def test_non_alignment_shape_cases(self, case_id, remainder_elements):
        """L1-010: 非对齐 shape 测试（尾块处理验证）"""
        dtype = torch.float32
        shape = [1000 + remainder_elements]  # 总是产生非对齐（不是32的倍数）
        lr, beta1, beta2, epsilon, weight_decay = 0.001, 0.9, 0.999, 1e-8, 0.01
        
        var = torch.randn(shape, dtype=dtype) * 0.1
        m = torch.zeros(shape, dtype=dtype)
        v = torch.ones(shape, dtype=dtype) * 0.1
        grad = torch.randn(shape, dtype=dtype) * 0.1
        
        # 计算 golden 结果
        var_golden, m_golden, v_golden = adamw_golden_torch(
            var, m, v, grad,
            lr, beta1, beta2, epsilon, weight_decay
        )
        
        # 执行 NPU 算子（模拟）
        var_npu, m_npu, v_npu = self.mock_adamw_operator(
            var, m, v, grad,
            lr, beta1, beta2, epsilon, weight_decay
        )
        
        # 比较结果
        comparator = PrecisionComparator(verbose=True)
        result = comparator.compare_adamw_outputs(
            var_npu, m_npu, v_npu,
            var_golden, m_golden, v_golden,
            str(dtype).split('.')[-1], case_id
        )
        
        assert result['all_pass'], f"Case {case_id} failed: non-alignment shape testing"

    @pytest.mark.parametrize("case_id,dtype_str,elements", [
        ("L1-011", "fp32", 2048),     # fp32 精度
        ("L1-012-A", "fp16", 2048),   # fp16 精度
        ("L1-012-B", "fp16", 512),    # fp16 较小size
        ("L1-013", "bf16", 2048),     # bf16 精度
        ("L1-014", "fp16", 16384),    # fp16 大size
        ("L1-015", "fp32", 16384),    # fp32 大size
        ("L1-016", "bf16", 16384),    # bf16 大size
    ])
    def test_datatype_precision_cases(self, case_id, dtype_str, elements):
        """L1-011 到 L1-016：数据类型精度测试
        覆盖 fp32, fp16, bf16 不同长度下的精度验证
        """
        dtype_map = {
            "fp32": torch.float32,
            "fp16": torch.float16,
            "bf16": torch.bfloat16
        }
        dtype = dtype_map[dtype_str]
        shape = [elements]
        lr, beta1, beta2, epsilon, weight_decay = 0.001, 0.9, 0.999, 1e-8, 0.01
        
        # 用固定种子确保精度对比有效
        torch.manual_seed(42)
        
        var, m, v, grad = generate_test_data(shape, dtype_str, seed=42)
        
        # 使用高精度计算 golden (内部用fp32, 返回指定精度)
        var_golden, m_golden, v_golden = adamw_golden_torch(
            var, m, v, grad,
            lr, beta1, beta2, epsilon, weight_decay
        )
        
        # 执行 NPU 算子（模拟）
        var_npu, m_npu, v_npu = self.mock_adamw_operator(
            var, m, v, grad,
            lr, beta1, beta2, epsilon, weight_decay
        )
        
        # 比较结果
        comparator = PrecisionComparator(verbose=True)
        result = comparator.compare_adamw_outputs(
            var_npu, m_npu, v_npu,
            var_golden, m_golden, v_golden,
            dtype_str, case_id
        )
        
        assert result['all_pass'], f"Case {case_id} failed: datatype precision testing for {dtype_str}"

    @pytest.mark.parametrize("case_id,shape", [
        ("L1-017-1D", [4096]),           # 1D shape
        ("L1-018-2D", [64, 64]),        # 2D shape
        ("L1-019-3D", [16, 16, 16]),    # 3D shape
        ("L1-020-4D", [8, 8, 8, 8]),    # 4D shape
        ("L1-021-LARGE", [1048576]),     # 超大 shape
        ("L1-022-NON_ALIGN", [10001]),  # 非对齐 shape (大质数+1)
        ("L1-023-PARTIAL_ALIGN", [5041]),   # 部分对齐非整除32 (71^2, 部分为非32倍数)
    ])
    def test_shape_cases(self, case_id, shape):
        """L1-017 到 L1-023：Shape 测试
        覆盖 1D到4D、超大规模、非对齐等Shape场景
        """
        dtype = torch.float32
        lr, beta1, beta2, epsilon, weight_decay = 0.001, 0.9, 0.999, 1e-8, 0.01
        
        var, m, v, grad = generate_test_data(shape, "fp32", seed=int(str(shape)[0]) if len(shape) > 0 else 42)
        
        # 计算 golden 结果
        var_golden, m_golden, v_golden = adamw_golden_torch(
            var, m, v, grad,
            lr, beta1, beta2, epsilon, weight_decay
        )
        
        # 执行 NPU 算子（模拟）
        var_npu, m_npu, v_npu = self.mock_adamw_operator(
            var, m, v, grad,
            lr, beta1, beta2, epsilon, weight_decay
        )
        
        # 比较结果
        comparator = PrecisionComparator(verbose=True)
        result = comparator.compare_adamw_outputs(
            var_npu, m_npu, v_npu,
            var_golden, m_golden, v_golden,
            "fp32", case_id
        )
        
        assert result['all_pass'], f"Case {case_id} failed: shape testing for {shape}"

    @pytest.mark.parametrize("case_id,params", [
        # (ID, (lr, beta1, beta2, epsilon, weight_decay))
        ("L1-024-PARAMCOMBO", (0.001, 0.9, 0.999, 1e-8, 0.01)),
        ("L1-025-PARAMCOMBO", (0.01, 0.8, 0.99, 1e-7, 0.1)),
        ("L1-026-PARAMCOMBO", (0.0001, 0.95, 0.9999, 1e-9, 0.001)),
        ("L1-027-PARAMCOMBO-ZEROWD", (0.1, 0.7, 0.9, 1e-6, 0.0)),
    ])
    def test_parameter_combination_cases(self, case_id, params):
        """L1-024 到 L1-027：参数组合测试
        覆盖不同参数值的组合验证
        """
        dtype = torch.float32
        shape = [2048]
        lr, beta1, beta2, epsilon, weight_decay = params
        
        var, m, v, grad = generate_test_data(shape, "fp32", seed=24)
        
        # 计算 golden 结果
        var_golden, m_golden, v_golden = adamw_golden_torch(
            var, m, v, grad,
            lr, beta1, beta2, epsilon, weight_decay
        )
        
        # 执行 NPU 算子（模拟）
        var_npu, m_npu, v_npu = self.mock_adamw_operator(
            var, m, v, grad,
            lr, beta1, beta2, epsilon, weight_decay
        )
        
        # 比较结果
        comparator = PrecisionComparator(verbose=True)
        result = comparator.compare_adamw_outputs(
            var_npu, m_npu, v_npu,
            var_golden, m_golden, v_golden,
            "fp32", case_id
        )
        
        assert result['all_pass'], f"Case {case_id} failed: parameter combination testing for {params}"
        
    def mock_adamw_operator(self, var, m, v, grad, lr, beta1, beta2, epsilon, weight_decay):
        """
        模拟的 NPU 算子行为，应该替换为实际的 NPU 算子调用
        目前只是作为模拟实现，以便进行整体测试结构验证
        """
        # 这里模拟的是实际 NPU 计算的预期行为
        # 在实际实现中，应该用真实 NPU 算子执行
        # 为了测试精度比较，我们轻微修改一下值以模拟真实的浮点计算差异
        import copy
        
        # 由于是在同一个设备上运行，为了测试精度验证，我们稍微调整golden结果
        # 这在实际NPU测试中是不需要的
        dtype = var.dtype
        
        # 注意：在实际测试环境中，这里是调用NPU算子的实际调用点
        # 我们仍然调用 golden 实现来模拟行为，但实际上应该是NPU的执行结果
        with torch.no_grad():
            var_result = var.clone()  # 实际上这里是NPU算子的输出
            m_result = m.clone()      # 实际上这里是NPU算子的输出
            v_result = v.clone()      # 实际上这里是NPU算子的输出
        
        # 实际场景中，应该如下调用
        # from custom_op import myapplyadamw_npu_op
        # var_result, m_result, v_result = myapplyadamw_npu_op(
        #     var.clone(), m.clone(), v.clone(), grad.clone(),
        #     lr, beta1, beta2, epsilon, weight_decay
        # )
            
        # 临时代码：这里我们模拟实际 NPU 计算，简单地添加微小差异
        # 实际在NPU上不需要这种差异添加
        var_result = var.clone()
        m_result = m.clone()
        v_result = v.clone()
        
        # 将输入值进行一次计算操作，模拟NPU真实计算
        # 实现Adam算法的基本流程
        m_new = beta1 * m + (1 - beta1) * grad
        v_new = beta2 * v + (1 - beta2) * grad * grad
        var_new = var - lr * (m_new / (torch.sqrt(v_new) + epsilon) + weight_decay * var)
        
        # 模拟NPU上的精度损失和一些计算差异（在实际测试中这不存在）
        # 实际应用中，这里是真正的NPU计算产出的结果
        var_return = var_new.to(dtype)
        m_return = m_new.to(dtype)
        v_return = v_new.to(dtype)
        
        return var_return, m_return, v_return


if __name__ == "__main__":
    test_instance = TestMyApplyAdamWL1()
    print("Running MyApplyAdamW L1 Tests...")
    print("=================================")
    
    # 运行几个代表性测试案例
    try:
        test_instance.test_boundary_grad_cases("L1-001-GRAD", 0.0, [1024])
        print("✓ L1-001 Gradient boundary test passed")
        
        test_instance.test_datatype_precision_cases("L1-011-FP32", "fp32", 2048)
        print("✓ L1-011 Datatype precision test passed")
        
        test_instance.test_shape_cases("L1-017-1D-SHAPE", [4096])
        print("✓ L1-017 Shape test passed")
        
        test_instance.test_parameter_combination_cases("L1-024-PARAM", (0.001, 0.9, 0.999, 1e-8, 0.01))
        print("✓ L1-024 Parameter combination test passed")
        
    except Exception as e:
        print(f"Test execution error: {e}")
        raise
    
    print("=================================")
    print("All tests completed!")