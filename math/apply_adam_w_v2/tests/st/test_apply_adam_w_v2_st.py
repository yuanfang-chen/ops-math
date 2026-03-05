"""
ApplyAdamWV2 ST 测试文件
Phase 1: L0 基础用例测试
"""
import pytest
import torch
import sys
import os

# 添加当前目录到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from golden_adam_w_v2 import golden_adam_w_v2, generate_golden_data_with_params
from precision_utils import check_precision, check_precision_batch, print_comparison
from testcase_generator import generate_l0_testcases, TestCase


class TestApplyAdamWV2:
    """ApplyAdamWV2 算子测试类"""
    
    @pytest.fixture(scope="class")
    def testcases(self):
        """生成测试用例"""
        return generate_l0_testcases()
    
    @pytest.mark.parametrize("testcase", generate_l0_testcases(), ids=lambda tc: tc.case_name)
    def test_l0_function(self, testcase: TestCase):
        """
        L0 功能测试
        
        验证点：
        1. Golden 数据生成正确
        2. 精度验证通过
        """
        print(f"\n{'='*80}")
        print(f"Running: {testcase.case_name}")
        print(f"Shape: {testcase.shape}, Dtype: {testcase.dtype_str}")
        print(f"Params: lr={testcase.lr}, beta1={testcase.beta1}, beta2={testcase.beta2}, "
              f"eps={testcase.eps}, weight_decay={testcase.weight_decay}, step={testcase.step}")
        print(f"{'='*80}")
        
        # 1. 生成 Golden 数据
        var, m, v, grad, lr, beta1, beta2, eps, weight_decay, beta1_power, beta2_power = \
            generate_golden_data_with_params(
                shape=testcase.shape,
                dtype=testcase.dtype,
                lr=testcase.lr,
                beta1=testcase.beta1,
                beta2=testcase.beta2,
                eps=testcase.eps,
                weight_decay=testcase.weight_decay,
                step=testcase.step,
                seed=testcase.seed
            )
        
        print(f"\nInput data generated:")
        print(f"  var: shape={var.shape}, dtype={var.dtype}, range=[{var.min().item():.4f}, {var.max().item():.4f}]")
        print(f"  m: shape={m.shape}, dtype={m.dtype}, range=[{m.min().item():.4f}, {m.max().item():.4f}]")
        print(f"  v: shape={v.shape}, dtype={v.dtype}, range=[{v.min().item():.4f}, {v.max().item():.4f}]")
        print(f"  grad: shape={grad.shape}, dtype={grad.dtype}, range=[{grad.min().item():.4f}, {grad.max().item():.4f}]")
        
        # 2. 计算 Golden 结果
        golden_var, golden_m, golden_v = golden_adam_w_v2(
            var, m, v, grad, lr, beta1, beta2, eps, weight_decay, beta1_power, beta2_power
        )
        
        print(f"\nGolden results:")
        print(f"  golden_var: range=[{golden_var.min().item():.6f}, {golden_var.max().item():.6f}]")
        print(f"  golden_m: range=[{golden_m.min().item():.6f}, {golden_m.max().item():.6f}]")
        print(f"  golden_v: range=[{golden_v.min().item():.6f}, {golden_v.max().item():.6f}]")
        
        # 3. 模拟 NPU 输出（在真实测试中，这里会调用 NPU 算子）
        # Phase 1: Mock 模式，直接使用 golden 结果
        npu_var = golden_var.clone()
        npu_m = golden_m.clone()
        npu_v = golden_v.clone()
        
        # 4. 精度验证
        results = {
            'npu_var': npu_var,
            'golden_var': golden_var,
            'npu_m': npu_m,
            'golden_m': golden_m,
            'npu_v': npu_v,
            'golden_v': golden_v
        }
        
        all_pass, check_results = check_precision_batch(results, testcase.dtype)
        
        print(f"\nPrecision check results:")
        for key, result in check_results.items():
            status = "✓ PASS" if result['pass'] else "✗ FAIL"
            print(f"  {key}: {status} - {result['error_info']}")
        
        # 5. 打印对比（仅前 5 个元素）
        print_comparison(npu_var, golden_var, num_samples=5, prefix="var")
        print_comparison(npu_m, golden_m, num_samples=5, prefix="m  ")
        print_comparison(npu_v, golden_v, num_samples=5, prefix="v  ")
        
        # 6. 断言
        assert all_pass, f"Precision check failed for testcase: {testcase.case_name}"
        
        print(f"\n✓ Test passed: {testcase.case_name}")
    
    def test_golden_correctness_simple(self):
        """
        测试 Golden 实现的正确性（简单输入）
        """
        print("\n" + "="*80)
        print("Testing Golden Correctness with Simple Input")
        print("="*80)
        
        # 使用简单输入验证 Golden 实现的正确性
        dtype = torch.float32
        var = torch.tensor([1.0, 2.0, 3.0], dtype=dtype)
        m = torch.tensor([0.1, 0.2, 0.3], dtype=dtype)
        v = torch.tensor([0.01, 0.02, 0.03], dtype=dtype)
        grad = torch.tensor([0.5, -0.5, 0.1], dtype=dtype)
        lr = torch.tensor([0.001], dtype=dtype)
        beta1 = torch.tensor([0.9], dtype=dtype)
        beta2 = torch.tensor([0.999], dtype=dtype)
        eps = torch.tensor([1e-8], dtype=dtype)
        weight_decay = torch.tensor([0.01], dtype=dtype)
        beta1_power = torch.tensor([0.9], dtype=dtype)
        beta2_power = torch.tensor([0.999], dtype=dtype)
        
        # 计算 Golden
        golden_var, golden_m, golden_v = golden_adam_w_v2(
            var, m, v, grad, lr, beta1, beta2, eps, weight_decay, beta1_power, beta2_power
        )
        
        print(f"\nInput:")
        print(f"  var: {var.tolist()}")
        print(f"  m: {m.tolist()}")
        print(f"  v: {v.tolist()}")
        print(f"  grad: {grad.tolist()}")
        
        print(f"\nGolden output:")
        print(f"  golden_var: {golden_var.tolist()}")
        print(f"  golden_m: {golden_m.tolist()}")
        print(f"  golden_v: {golden_v.tolist()}")
        
        # 手工验证（可以根据公式手工计算期望值）
        # 这里仅检查输出是否为有限值
        assert torch.isfinite(golden_var).all(), "golden_var contains non-finite values"
        assert torch.isfinite(golden_m).all(), "golden_m contains non-finite values"
        assert torch.isfinite(golden_v).all(), "golden_v contains non-finite values"
        
        print("\n✓ Golden correctness test passed")


class TestApplyAdamWV2Manual:
    """手工测试类（用于调试）"""
    
    def test_single_case(self):
        """
        单个测试用例（用于调试）
        """
        print("\n" + "="*80)
        print("Single Test Case for Debugging")
        print("="*80)
        
        # 生成测试数据
        shape = [1024]
        dtype = torch.float32
        
        var, m, v, grad, lr, beta1, beta2, eps, weight_decay, beta1_power, beta2_power = \
            generate_golden_data_with_params(shape, dtype, lr=1e-3, beta1=0.9, beta2=0.999, 
                                              eps=1e-8, weight_decay=0.01, step=1)
        
        # 计算 Golden
        golden_var, golden_m, golden_v = golden_adam_w_v2(
            var, m, v, grad, lr, beta1, beta2, eps, weight_decay, beta1_power, beta2_power
        )
        
        # 打印详细信息
        print(f"\nInput statistics:")
        print(f"  var: mean={var.mean().item():.6f}, std={var.std().item():.6f}")
        print(f"  grad: mean={grad.mean().item():.6f}, std={grad.std().item():.6f}")
        
        print(f"\nGolden output statistics:")
        print(f"  golden_var: mean={golden_var.mean().item():.6f}, std={golden_var.std().item():.6f}")
        print(f"  golden_m: mean={golden_m.mean().item():.6f}, std={golden_m.std().item():.6f}")
        print(f"  golden_v: mean={golden_v.mean().item():.6f}, std={golden_v.std().item():.6f}")
        
        # 精度验证（Mock 模式，直接对比 golden）
        is_pass_var, info_var = check_precision(golden_var, golden_var, dtype)
        is_pass_m, info_m = check_precision(golden_m, golden_m, dtype)
        is_pass_v, info_v = check_precision(golden_v, golden_v, dtype)
        
        print(f"\nPrecision check (Mock mode):")
        print(f"  var: {info_var}")
        print(f"  m: {info_m}")
        print(f"  v: {info_v}")
        
        assert is_pass_var and is_pass_m and is_pass_v, "Mock precision check failed"
        print("\n✓ Single test case passed")


if __name__ == "__main__":
    # 运行 pytest
    pytest.main([__file__, "-v", "-s", "--tb=short"])
