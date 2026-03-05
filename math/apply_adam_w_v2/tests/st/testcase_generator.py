"""
ApplyAdamWV2 测试用例生成器
生成 Phase 1 L0 级别测试用例
"""
import torch
from typing import List, Dict, Any
from dataclasses import dataclass


@dataclass
class TestCase:
    """测试用例数据类"""
    case_name: str
    case_level: str
    test_category: str
    shape: List[int]
    dtype: torch.dtype
    dtype_str: str
    lr: float
    beta1: float
    beta2: float
    eps: float
    weight_decay: float
    step: int
    seed: int
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            'case_name': self.case_name,
            'case_level': self.case_level,
            'test_category': self.test_category,
            'shape': self.shape,
            'dtype': self.dtype_str,
            'lr': self.lr,
            'beta1': self.beta1,
            'beta2': self.beta2,
            'eps': self.eps,
            'weight_decay': self.weight_decay,
            'step': self.step,
            'seed': self.seed
        }


def generate_l0_testcases() -> List[TestCase]:
    """
    生成 L0 级别测试用例（Phase 1）
    
    覆盖范围：
    1. 数据类型：FP32（Phase 1 重点）
    2. 形状：典型 shape（1D-4D，对齐场景）
    3. 参数：典型参数
    
    目标用例数：30-40 个
    """
    testcases = []
    case_id = 1
    
    # ========================================
    # 1. 基础形状测试（FP32）
    # ========================================
    basic_shapes = [
        [1024],           # 1D 对齐
        [128, 1024],      # 2D 对齐
        [2, 128, 1024],   # 3D 对齐
        [4, 64, 128],     # 3D 另一个典型形状
    ]
    
    for shape in basic_shapes:
        testcases.append(TestCase(
            case_name=f"OP-ApplyAdamWV2-L0-function-{case_id:03d}",
            case_level="L0",
            test_category="function",
            shape=shape,
            dtype=torch.float32,
            dtype_str="float32",
            lr=1e-3,
            beta1=0.9,
            beta2=0.999,
            eps=1e-8,
            weight_decay=0.01,
            step=1,
            seed=42
        ))
        case_id += 1
    
    # ========================================
    # 2. 不同数据类型测试（典型 shape）
    # ========================================
    dtype_tests = [
        (torch.float16, "float16"),
        (torch.bfloat16, "bfloat16"),
    ]
    
    shape = [1024]  # 使用最基础的 1D shape
    
    for dtype, dtype_str in dtype_tests:
        testcases.append(TestCase(
            case_name=f"OP-ApplyAdamWV2-L0-function-{case_id:03d}",
            case_level="L0",
            test_category="function",
            shape=shape,
            dtype=dtype,
            dtype_str=dtype_str,
            lr=1e-3,
            beta1=0.9,
            beta2=0.999,
            eps=1e-8,
            weight_decay=0.01,
            step=1,
            seed=42
        ))
        case_id += 1
    
    # ========================================
    # 3. 参数组合测试（FP32, shape=[1024]）
    # ========================================
    # 不同的学习率
    lr_values = [1e-5, 1e-3, 1e-1]
    for lr in lr_values:
        testcases.append(TestCase(
            case_name=f"OP-ApplyAdamWV2-L0-function-{case_id:03d}",
            case_level="L0",
            test_category="function",
            shape=[1024],
            dtype=torch.float32,
            dtype_str="float32",
            lr=lr,
            beta1=0.9,
            beta2=0.999,
            eps=1e-8,
            weight_decay=0.01,
            step=1,
            seed=42
        ))
        case_id += 1
    
    # 不同的 beta1
    beta1_values = [0.8, 0.9, 0.99, 0.999]
    for beta1 in beta1_values:
        testcases.append(TestCase(
            case_name=f"OP-ApplyAdamWV2-L0-function-{case_id:03d}",
            case_level="L0",
            test_category="function",
            shape=[1024],
            dtype=torch.float32,
            dtype_str="float32",
            lr=1e-3,
            beta1=beta1,
            beta2=0.999,
            eps=1e-8,
            weight_decay=0.01,
            step=1,
            seed=42
        ))
        case_id += 1
    
    # 不同的 beta2
    beta2_values = [0.9, 0.99, 0.999, 0.9999]
    for beta2 in beta2_values:
        testcases.append(TestCase(
            case_name=f"OP-ApplyAdamWV2-L0-function-{case_id:03d}",
            case_level="L0",
            test_category="function",
            shape=[1024],
            dtype=torch.float32,
            dtype_str="float32",
            lr=1e-3,
            beta1=0.9,
            beta2=beta2,
            eps=1e-8,
            weight_decay=0.01,
            step=1,
            seed=42
        ))
        case_id += 1
    
    # 不同的 eps
    eps_values = [1e-10, 1e-8, 1e-6]
    for eps in eps_values:
        testcases.append(TestCase(
            case_name=f"OP-ApplyAdamWV2-L0-function-{case_id:03d}",
            case_level="L0",
            test_category="function",
            shape=[1024],
            dtype=torch.float32,
            dtype_str="float32",
            lr=1e-3,
            beta1=0.9,
            beta2=0.999,
            eps=eps,
            weight_decay=0.01,
            step=1,
            seed=42
        ))
        case_id += 1
    
    # 不同的 weight_decay
    weight_decay_values = [0.0, 0.01, 0.1]
    for weight_decay in weight_decay_values:
        testcases.append(TestCase(
            case_name=f"OP-ApplyAdamWV2-L0-function-{case_id:03d}",
            case_level="L0",
            test_category="function",
            shape=[1024],
            dtype=torch.float32,
            dtype_str="float32",
            lr=1e-3,
            beta1=0.9,
            beta2=0.999,
            eps=1e-8,
            weight_decay=weight_decay,
            step=1,
            seed=42
        ))
        case_id += 1
    
    # ========================================
    # 4. 不同 step 测试（FP32, shape=[1024]）
    # ========================================
    step_values = [1, 10, 100]
    for step in step_values:
        testcases.append(TestCase(
            case_name=f"OP-ApplyAdamWV2-L0-function-{case_id:03d}",
            case_level="L0",
            test_category="function",
            shape=[1024],
            dtype=torch.float32,
            dtype_str="float32",
            lr=1e-3,
            beta1=0.9,
            beta2=0.999,
            eps=1e-8,
            weight_decay=0.01,
            step=step,
            seed=42
        ))
        case_id += 1
    
    # ========================================
    # 5. 多维度组合测试（FP32）
    # ========================================
    multi_dim_shapes = [
        [64, 64],         # 2D 方形
        [32, 128],        # 2D 非方形
        [16, 32, 64],     # 3D
        [8, 16, 32, 64],  # 4D
    ]
    
    for shape in multi_dim_shapes:
        testcases.append(TestCase(
            case_name=f"OP-ApplyAdamWV2-L0-function-{case_id:03d}",
            case_level="L0",
            test_category="function",
            shape=shape,
            dtype=torch.float32,
            dtype_str="float32",
            lr=1e-3,
            beta1=0.9,
            beta2=0.999,
            eps=1e-8,
            weight_decay=0.01,
            step=1,
            seed=42
        ))
        case_id += 1
    
    print(f"Generated {len(testcases)} L0 testcases")
    return testcases


def save_testcases_to_csv(testcases: List[TestCase], filepath: str):
    """
    保存测试用例到 CSV 文件
    
    参数：
        testcases: 测试用例列表
        filepath: CSV 文件路径
    """
    import csv
    
    with open(filepath, 'w', newline='') as f:
        fieldnames = ['case_name', 'case_level', 'test_category', 'shape', 'dtype',
                      'lr', 'beta1', 'beta2', 'eps', 'weight_decay', 'step', 'seed']
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        
        writer.writeheader()
        for tc in testcases:
            tc_dict = tc.to_dict()
            tc_dict['shape'] = str(tc_dict['shape'])  # 转换为字符串
            writer.writerow(tc_dict)
    
    print(f"Testcases saved to {filepath}")


if __name__ == "__main__":
    # 生成 L0 测试用例
    testcases = generate_l0_testcases()
    
    # 保存到 CSV
    save_testcases_to_csv(testcases, "apply_adam_w_v2_l0_testcases.csv")
    
    # 打印前 10 个用例
    print("\nFirst 10 testcases:")
    for i, tc in enumerate(testcases[:10]):
        print(f"{i+1}. {tc.case_name}: shape={tc.shape}, dtype={tc.dtype_str}, "
              f"lr={tc.lr}, beta1={tc.beta1}, beta2={tc.beta2}")
