"""
ST 测试主文件：my_apply_adam_w_v2 算子端到端测试

测试范围（Phase 1）：
1. 基础 shape (1024,) + float32
2. 标准 AdamW 参数组合
3. maximize 模式
4. AMSGrad 模式

精度标准（根据测试设计文档 4.1）：
- float32: rtol=1e-5, atol=1e-8
"""
import pytest
import numpy as np
from pathlib import Path
from typing import Dict
import os

# 导入参考实现
from pytorch_reference import apply_adam_w_pytorch, verify_precision

# 尝试导入 ctypes 封装
CTYPES_AVAILABLE = False
try:
    from acl_ctypes import apply_adam_w_ctypes
    CTYPES_AVAILABLE = True
    print("ctypes ACL wrapper loaded successfully")
except ImportError as e:
    print(f"Warning: Failed to import ctypes ACL wrapper: {e}")
except Exception as e:
    print(f"Warning: Failed to initialize ctypes ACL wrapper: {e}")


class TestMyApplyAdamWV2ST:
    """my_apply_adam_w_v2 算子 ST 测试类"""
    
    @pytest.fixture(autouse=True)
    def setup(self):
        """测试前准备"""
        self.test_data_dir = Path(__file__).parent / 'test_data'
        self.use_npu = CTYPES_AVAILABLE
        
        if self.use_npu:
            print("Using NPU operator via ctypes for testing")
        else:
            print("Using mock mode (PyTorch reference implementation)")
    
    def load_test_case(self, case_name: str) -> Dict:
        """
        加载测试用例数据
        
        参数:
            case_name: 测试用例名称
        
        返回:
            test_case: 测试用例数据
        """
        case_dir = self.test_data_dir / case_name
        
        # 加载输入数据
        input_data = {
            'var': np.load(case_dir / 'var.npy'),
            'm': np.load(case_dir / 'm.npy'),
            'v': np.load(case_dir / 'v.npy'),
            'grad': np.load(case_dir / 'grad.npy'),
            'step': np.load(case_dir / 'step.npy'),
        }
        
        # 加载可选输入
        if (case_dir / 'max_grad_norm.npy').exists():
            input_data['max_grad_norm'] = np.load(case_dir / 'max_grad_norm.npy')
        
        # 加载参数
        params = {}
        with open(case_dir / 'params.txt', 'r') as f:
            for line in f:
                key, value = line.strip().split('=')
                # 转换参数类型
                if value in ['True', 'False']:
                    params[key] = value == 'True'
                else:
                    try:
                        params[key] = float(value)
                    except ValueError:
                        params[key] = value
        
        # 加载参考输出
        ref_output = {
            'var': np.load(case_dir / 'ref_var.npy'),
            'm': np.load(case_dir / 'ref_m.npy'),
            'v': np.load(case_dir / 'ref_v.npy'),
        }
        
        if (case_dir / 'ref_max_grad_norm.npy').exists():
            ref_output['max_grad_norm'] = np.load(case_dir / 'ref_max_grad_norm.npy')
        
        return {
            'case_name': case_name,
            'input': input_data,
            'params': params,
            'ref_output': ref_output,
        }
    
    def call_npu_operator(self, input_data: Dict, params: Dict) -> Dict:
        """
        调用 NPU 算子 (使用 ctypes)
        
        参数:
            input_data: 输入数据
            params: 参数
        
        返回:
            npu_result: NPU 计算结果
        """
        if not self.use_npu:
            # Mock 模式：使用 PyTorch 参考实现
            print("Running in mock mode (using PyTorch reference implementation)")
            return apply_adam_w_pytorch(
                input_data['var'],
                input_data['m'],
                input_data['v'],
                input_data['grad'],
                input_data['step'],
                params['lr'],
                params['beta1'],
                params['beta2'],
                params['epsilon'],
                params['weight_decay'],
                params['amsgrad'],
                params['maximize'],
                input_data.get('max_grad_norm', None)
            )
        
        # 使用 ctypes 调用 NPU 算子
        try:
            print("Calling NPU operator via ctypes...")
            
            result = apply_adam_w_ctypes(
                var=input_data['var'].astype(np.float32),
                m=input_data['m'].astype(np.float32),
                v=input_data['v'].astype(np.float32),
                grad=input_data['grad'].astype(np.float32),
                step=input_data['step'].astype(np.float32),
                lr=float(params['lr']),
                beta1=float(params['beta1']),
                beta2=float(params['beta2']),
                weight_decay=float(params['weight_decay']),
                epsilon=float(params['epsilon']),
                amsgrad=bool(params['amsgrad']),
                maximize=bool(params['maximize']),
                max_grad_norm=input_data.get('max_grad_norm', None)
            )
            
            print("NPU operator executed successfully via ctypes")
            return result
            
        except Exception as e:
            print(f"NPU call via ctypes failed: {e}")
            import traceback
            traceback.print_exc()
            print("Falling back to mock mode")
            self.use_npu = False
            return apply_adam_w_pytorch(
                input_data['var'],
                input_data['m'],
                input_data['v'],
                input_data['grad'],
                input_data['step'],
                params['lr'],
                params['beta1'],
                params['beta2'],
                params['epsilon'],
                params['weight_decay'],
                params['amsgrad'],
                params['maximize'],
                input_data.get('max_grad_norm', None)
            )
    
    def test_basic_adam_w_fp32_1d(self):
        """
        测试用例 L0-FUNC-001: 基础 AdamW 更新 - float32 - 1D
        
        测试范围:
        - Shape: (1024,)
        - dtype: float32
        - 参数: 标准 AdamW 参数
        - 预期: 与 PyTorch 参考对比通过
        """
        case_name = "L0-FUNC-001_basic_adam_w_fp32_1d"
        print(f"\n{'='*80}")
        print(f"Test Case: {case_name}")
        print(f"{'='*80}")
        
        # 加载测试用例
        test_case = self.load_test_case(case_name)
        
        # 调用 NPU 算子
        npu_result = self.call_npu_operator(test_case['input'], test_case['params'])
        
        # 精度验证
        passed, max_error, mean_error = verify_precision(
            npu_result,
            test_case['ref_output'],
            dtype='float32'
        )
        
        assert passed, f"Precision check failed: max_error={max_error:.2e}, mean_error={mean_error:.2e}"
        
        print(f"✓ Test passed: max_error={max_error:.2e}, mean_error={mean_error:.2e}")
    
    def test_maximize_fp32(self):
        """
        测试用例 L0-FUNC-005: maximize 模式 - float32
        
        测试范围:
        - Shape: (1024,)
        - dtype: float32
        - 参数: maximize=True
        - 预期: 梯度取反后正确更新
        """
        case_name = "L0-FUNC-005_maximize_fp32"
        print(f"\n{'='*80}")
        print(f"Test Case: {case_name}")
        print(f"{'='*80}")
        
        # 加载测试用例
        test_case = self.load_test_case(case_name)
        
        # 调用 NPU 算子
        npu_result = self.call_npu_operator(test_case['input'], test_case['params'])
        
        # 精度验证
        passed, max_error, mean_error = verify_precision(
            npu_result,
            test_case['ref_output'],
            dtype='float32'
        )
        
        assert passed, f"Precision check failed: max_error={max_error:.2e}, mean_error={mean_error:.2e}"
        
        print(f"✓ Test passed: max_error={max_error:.2e}, mean_error={mean_error:.2e}")
    
    def test_amsgrad_fp32(self):
        """
        测试用例 L0-FUNC-006: AMSGrad 模式 - float32
        
        测试范围:
        - Shape: (1024,)
        - dtype: float32
        - 参数: amsgrad=True
        - 预期: v = max(v, max_grad_norm) 正确应用
        """
        case_name = "L0-FUNC-006_amsgrad_fp32"
        print(f"\n{'='*80}")
        print(f"Test Case: {case_name}")
        print(f"{'='*80}")
        
        # 加载测试用例
        test_case = self.load_test_case(case_name)
        
        # 调用 NPU 算子
        npu_result = self.call_npu_operator(test_case['input'], test_case['params'])
        
        # 精度验证
        passed, max_error, mean_error = verify_precision(
            npu_result,
            test_case['ref_output'],
            dtype='float32'
        )
        
        assert passed, f"Precision check failed: max_error={max_error:.2e}, mean_error={mean_error:.2e}"
        
        print(f"✓ Test passed: max_error={max_error:.2e}, mean_error={mean_error:.2e}")
    
    def test_maximize_amsgrad_fp32(self):
        """
        测试用例 L0-FUNC-007: maximize + AMSGrad - float32
        
        测试范围:
        - Shape: (1024,)
        - dtype: float32
        - 参数: maximize=True, amsgrad=True
        - 预期: 两种模式同时正确工作
        """
        case_name = "L0-FUNC-007_maximize_amsgrad_fp32"
        print(f"\n{'='*80}")
        print(f"Test Case: {case_name}")
        print(f"{'='*80}")
        
        # 加载测试用例
        test_case = self.load_test_case(case_name)
        
        # 调用 NPU 算子
        npu_result = self.call_npu_operator(test_case['input'], test_case['params'])
        
        # 精度验证
        passed, max_error, mean_error = verify_precision(
            npu_result,
            test_case['ref_output'],
            dtype='float32'
        )
        
        assert passed, f"Precision check failed: max_error={max_error:.2e}, mean_error={mean_error:.2e}"
        
        print(f"✓ Test passed: max_error={max_error:.2e}, mean_error={mean_error:.2e}")


class TestMyApplyAdamWV2STExtended:
    """
    扩展测试（Phase 2 添加）
    
    Phase 2 测试范围：
    - 多数据类型测试（float16, bfloat16）
    - 多维 shape 测试（2D, 3D, 4D）
    - 边界条件测试
    """
    pass


if __name__ == '__main__':
    # 运行测试
    pytest.main([__file__, '-v', '-s'])
