"""
MyRmsNorm PyTorch Golden Implementation
用于生成MyRmsNorm算子的参考实现
"""

import torch
import numpy as np

def my_rms_norm_golden(x, weight, epsilon=1e-6):
    """
    MyRmsNorm标杆实现
    
    Args:
        x: torch.Tensor, shape [*, H]
        weight: torch.Tensor, shape [H]
        epsilon: float, 防除零参数
    
    Returns:
        y: torch.Tensor, shape [*, H]
    """
    # 计算均方值
    variance = x.pow(2).mean(-1, keepdim=True)
    # 计算RMS的倒数
    inv_rms = torch.rsqrt(variance + epsilon)
    # 归一化并缩放
    y = x * inv_rms * weight
    return y

def generate_test_data(shape, dtype, epsilon=1e-6, value_range=(-1, 1)):
    """
    生成测试数据
    
    Args:
        shape: list, 输入shape
        dtype: torch.dtype, 数据类型
        epsilon: float, epsilon参数
        value_range: tuple, 数值范围
    
    Returns:
        x: torch.Tensor
        weight: torch.Tensor
        y: torch.Tensor
        epsilon: float
    """
    H = shape[-1]
    
    # 生成输入数据
    if dtype == torch.float16:
        x = torch.empty(shape, dtype=torch.float32).uniform_(*value_range).half()
        weight = torch.empty([H], dtype=torch.float32).uniform_(*value_range).half()
    else:
        x = torch.empty(shape, dtype=dtype).uniform_(*value_range)
        weight = torch.empty([H], dtype=dtype).uniform_(*value_range)
    
    # 计算golden输出
    y = my_rms_norm_golden(x.float(), weight.float(), epsilon).to(dtype)
    
    return x, weight, y, epsilon

if __name__ == "__main__":
    # 测试示例
    shape = [2, 1024]
    dtype = torch.float16
    epsilon = 1e-6
    
    x, weight, y_golden, eps = generate_test_data(shape, dtype, epsilon)
    print(f"Input shape: {shape}")
    print(f"Input dtype: {dtype}")
    print(f"Epsilon: {epsilon}")
    print(f"Output shape: {y_golden.shape}")
    print(f"Golden output mean: {y_golden.mean().item():.6f}")
