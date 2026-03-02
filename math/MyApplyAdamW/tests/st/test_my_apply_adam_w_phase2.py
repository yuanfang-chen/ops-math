import pytest
import numpy as np
import torch
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..', '..'))

from tests.st.comparator import PrecisionComparator
from tests.st.aclnnApplyAdamW.executor_aclnnApplyAdamW import executor

class TestMyApplyAdamWPhase2:
    """Phase 2 功能验证测试"""
    
    @pytest.mark.parametrize("dtype_str, atol, rtol", [
        ("float16", 0.001, 0.001),  # fp16 测试
        ("float32", 0.0001, 0.0001),  # fp32 测试
        ("bfloat16", 0.004, 0.004)   # bf16 测试
    ])
    def test_datatype_support(self, dtype_str, atol, rtol):
        """测试多数据类型支持"""
        dtype_map = {
            "float16": torch.float16,
            "float32": torch.float32,
            "bfloat16": torch.bfloat16
        }
        dtype = dtype_map[dtype_str]
        
        # 准备测试数据
        shape = [1024]  # 针对小规模Tiling场景
        var = torch.randn(shape, dtype=dtype).to("cpu")
        m = torch.zeros(shape, dtype=dtype).to("cpu") 
        v = torch.zeros(shape, dtype=dtype).to("cpu") 
        grad = torch.randn(shape, dtype=dtype).to("cpu") 
        lr = 0.001
        beta1 = 0.9
        beta2 = 0.999
        epsilon = 1e-8
        weight_decay = 0.01
        
        # 计算 Golden 结果 (使用 fp32 进行高精度计算，然后转换回原精度)
        var_np = var.cpu().numpy().astype(np.float32)
        m_np = m.cpu().numpy().astype(np.float32)
        v_np = v.cpu().numpy().astype(np.float32)
        grad_np = grad.cpu().numpy().astype(np.float32)
        
        # 计算 AdamW 更新 (高精度计算)
        m_new_np = beta1 * m_np + (1 - beta1) * grad_np
        v_new_np = beta2 * v_np + (1 - beta2) * grad_np * grad_np
        var_new_np = var_np - lr * (m_new_np / (np.sqrt(v_new_np) + epsilon) + weight_decay * var_np)
        
        # 转换回原始精度
        expected_var = torch.from_numpy(var_new_np).type(dtype)
        expected_m = torch.from_numpy(m_new_np).type(dtype) 
        expected_v = torch.from_numpy(v_new_np).type(dtype)
        
        # 执行 NPU 算子
        actual_results = executor.run_test(
            var.clone(), m.clone(), v.clone(), grad.clone(), 
            lr, beta1, beta2, epsilon, weight_decay
        )
        
        # 精度验证
        var_result, m_result, v_result = actual_results
        comparator = PrecisionComparator(var_result.dtype)
        
        result_var = comparator.compare_single_tensor(var_result.cpu(), expected_var, str(var_result.dtype).split('.')[-1], "var")
        result_m = comparator.compare_single_tensor(m_result.cpu(), expected_m, str(m_result.dtype).split('.')[-1], "m")
        result_v = comparator.compare_single_tensor(v_result.cpu(), expected_v, str(v_result.dtype).split('.')[-1], "v")
        
        assert result_var["is_pass"], f"var tensor failed precision validation"
        assert result_m["is_pass"], f"m tensor failed precision validation"
        assert result_v["is_pass"], f"v tensor failed precision validation"

    @pytest.mark.parametrize("shape", [
        [512],      # 小规模 (small tiling)
        [65536],    # 中规模 (medium tiling)
        [1048577]   # 大规模 (large tiling)
    ])
    def test_tiling_scenarios(self, shape):
        """测试不同 Tiling 场景"""
        # 使用 fp32 进行测试
        dtype = torch.float32
        
        var = torch.randn(shape, dtype=dtype).to("cpu")
        m = torch.zeros(shape, dtype=dtype).to("cpu") 
        v = torch.zeros(shape, dtype=dtype).to("cpu") 
        grad = torch.randn(shape, dtype=dtype).to("cpu") 
        lr = 0.001
        beta1 = 0.9
        beta2 = 0.999
        epsilon = 1e-8
        weight_decay = 0.01
        
        # 计算 Golden 结果 
        var_np = var.cpu().numpy()
        m_np = m.cpu().numpy()
        v_np = v.cpu().numpy()
        grad_np = grad.cpu().numpy()
        
        m_new_np = beta1 * m_np + (1 - beta1) * grad_np
        v_new_np = beta2 * v_np + (1 - beta2) * grad_np * grad_np
        var_new_np = var_np - lr * (m_new_np / (np.sqrt(v_new_np) + epsilon) + weight_decay * var_np)
        
        expected_var = torch.from_numpy(var_new_np)
        expected_m = torch.from_numpy(m_new_np) 
        expected_v = torch.from_numpy(v_new_np)
        
        # 执行 NPU 算子
        actual_results = executor.run_test(
            var.clone(), m.clone(), v.clone(), grad.clone(), 
            lr, beta1, beta2, epsilon, weight_decay
        )
        
        # 精度验证 (fp32)
        var_result, m_result, v_result = actual_results
        comparator = PrecisionComparator(var_result.dtype)
        
        result_var = comparator.compare_single_tensor(var_result.cpu(), expected_var, str(var_result.dtype).split('.')[-1], "var")
        result_m = comparator.compare_single_tensor(m_result.cpu(), expected_m, str(m_result.dtype).split('.')[-1], "m")
        result_v = comparator.compare_single_tensor(v_result.cpu(), expected_v, str(v_result.dtype).split('.')[-1], "v")
        
        assert result_var["is_pass"], f"var tensor failed precision validation"
        assert result_m["is_pass"], f"m tensor failed precision validation"
        assert result_v["is_pass"], f"v tensor failed precision validation"

if __name__ == "__main__":
    pytest.main([__file__, "-v"])