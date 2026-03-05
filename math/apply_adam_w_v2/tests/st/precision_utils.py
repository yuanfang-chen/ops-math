"""
ApplyAdamWV2 精度验证工具
提供精度比对、误差计算等功能
"""
import torch
import numpy as np
from typing import Tuple


def calculate_error(npu_result: torch.Tensor, golden_result: torch.Tensor) -> Tuple[float, float, float, float]:
    """
    计算误差指标
    
    参数：
        npu_result: NPU 计算结果
        golden_result: Golden 参考结果
    
    返回：
        max_abs_error: 最大绝对误差
        max_rel_error: 最大相对误差
        mean_abs_error: 平均绝对误差
        mean_rel_error: 平均相对误差
    """
    # 确保类型一致
    npu_result = npu_result.float()
    golden_result = golden_result.float()
    
    # 绝对误差
    abs_error = torch.abs(npu_result - golden_result)
    max_abs_error = torch.max(abs_error).item()
    mean_abs_error = torch.mean(abs_error).item()
    
    # 相对误差（避免除零）
    rel_error = abs_error / (torch.abs(golden_result) + 1e-10)
    max_rel_error = torch.max(rel_error).item()
    mean_rel_error = torch.mean(rel_error).item()
    
    return max_abs_error, max_rel_error, mean_abs_error, mean_rel_error


def check_precision(npu_result: torch.Tensor, golden_result: torch.Tensor, 
                    dtype: torch.dtype) -> Tuple[bool, str]:
    """
    精度检查
    
    参数：
        npu_result: NPU 计算结果
        golden_result: Golden 参考结果
        dtype: 数据类型
    
    返回：
        is_pass: 是否通过
        error_info: 错误信息
    """
    # 根据数据类型设置精度阈值
    if dtype == torch.float16:
        rtol, atol = 1e-3, 1e-5
    elif dtype == torch.bfloat16:
        rtol, atol = 1e-2, 1e-4
    else:  # float32
        rtol, atol = 1e-4, 1e-6
    
    # 检查 NaN 和 Inf
    if torch.isnan(npu_result).any():
        return False, "NPU result contains NaN!"
    if torch.isinf(npu_result).any():
        return False, "NPU result contains Inf!"
    if torch.isnan(golden_result).any():
        return False, "Golden result contains NaN!"
    if torch.isinf(golden_result).any():
        return False, "Golden result contains Inf!"
    
    # 使用 torch.allclose 进行比对
    is_pass = torch.allclose(npu_result, golden_result, rtol=rtol, atol=atol)
    
    if not is_pass:
        max_abs, max_rel, mean_abs, mean_rel = calculate_error(npu_result, golden_result)
        error_info = (
            f"Precision check failed! "
            f"max_abs={max_abs:.2e}, max_rel={max_rel:.2e}, "
            f"mean_abs={mean_abs:.2e}, mean_rel={mean_rel:.2e}"
        )
    else:
        error_info = "Precision check passed!"
    
    return is_pass, error_info


def check_precision_batch(results: dict, dtype: torch.dtype) -> Tuple[bool, dict]:
    """
    批量精度检查（检查 var、m、v 三个输出）
    
    参数：
        results: 包含 'var', 'm', 'v' 的字典
        dtype: 数据类型
    
    返回：
        all_pass: 是否全部通过
        check_results: 各项检查结果
    """
    all_pass = True
    check_results = {}
    
    for key in ['var', 'm', 'v']:
        npu_result = results[f'npu_{key}']
        golden_result = results[f'golden_{key}']
        
        is_pass, error_info = check_precision(npu_result, golden_result, dtype)
        check_results[key] = {
            'pass': is_pass,
            'error_info': error_info
        }
        
        if not is_pass:
            all_pass = False
    
    return all_pass, check_results


def print_comparison(npu_result: torch.Tensor, golden_result: torch.Tensor, 
                     num_samples: int = 5, prefix: str = ""):
    """
    打印对比结果
    
    参数：
        npu_result: NPU 计算结果
        golden_result: Golden 参考结果
        num_samples: 打印样本数
        prefix: 前缀字符串
    """
    print(f"\n{prefix}Comparison (first {num_samples} elements):")
    print(f"{'Index':<8} {'NPU':<15} {'Golden':<15} {'Diff':<15}")
    print("-" * 60)
    
    for i in range(min(num_samples, npu_result.numel())):
        npu_val = npu_result.flatten()[i].item()
        golden_val = golden_result.flatten()[i].item()
        diff = abs(npu_val - golden_val)
        print(f"{i:<8} {npu_val:<15.6f} {golden_val:<15.6f} {diff:<15.2e}")


if __name__ == "__main__":
    # 简单测试
    print("Testing Precision Utils...")
    
    # 创建测试数据
    dtype = torch.float32
    npu_result = torch.randn(1024, dtype=dtype)
    golden_result = npu_result.clone() + torch.randn(1024, dtype=dtype) * 1e-7
    
    # 测试精度检查
    is_pass, error_info = check_precision(npu_result, golden_result, dtype)
    print(f"Precision check: {is_pass}, Info: {error_info}")
    
    # 测试误差计算
    max_abs, max_rel, mean_abs, mean_rel = calculate_error(npu_result, golden_result)
    print(f"Errors: max_abs={max_abs:.2e}, max_rel={max_rel:.2e}, "
          f"mean_abs={mean_abs:.2e}, mean_rel={mean_rel:.2e}")
    
    # 测试打印对比
    print_comparison(npu_result, golden_result, num_samples=10, prefix="Test ")
    
    print("Precision utils test passed!")
