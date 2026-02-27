#!/usr/bin/env python3
"""
HardSwish 算子 ACLNN 接口测试
使用 torch.nn.functional.hardswish 在 NPU 上验证算子精度

公式: hard_swish(x) = x * clamp(x + 3, 0, 6) / 6
"""

import torch
import torch_npu
import numpy as np

def check_npu():
    if not torch.npu.is_available():
        print("NPU 不可用!")
        return False
    
    print(f"NPU 设备: {torch.npu.get_device_name(0)}")
    print(f"NPU 数量: {torch.npu.device_count()}")
    print(f"当前设备: {torch.npu.current_device()}")
    print()
    return True

def test_aclnn_hard_swish():
    """测试 hardswish (使用 torch.nn.functional.hardswish)"""
    print("=== 测试 aclnnHardSwish (通过 torch.nn.functional.hardswish) ===")
    
    shape = [20]
    dtype = torch.float32
    
    x = torch.randn(shape, dtype=torch.float32)
    x_npu = x.to("npu")
    
    y = torch.nn.functional.hardswish(x_npu)
    
    y_cpu = y.cpu()
    
    expected = x * torch.clamp(x + 3, 0, 6) / 6
    
    error = torch.abs(y_cpu - expected)
    max_error = error.max().item()
    mean_error = error.mean().item()
    
    print(f"输出: {y_cpu}")
    print(f"期望: {expected}")
    print(f"最大误差: {max_error:.8f}")
    print(f"平均误差: {mean_error:.12f}")
    print(f"测试结果: {'通过' if max_error < 0.001 else '失败'}")
    
    print("\n=== 测试大规模张量 ===")
    shape = [1024, 1024]
    dtype = torch.float32
    
    x = torch.randn(shape, dtype=torch.float32)
    x_npu = x.to("npu")
    
    y = torch.nn.functional.hardswish(x_npu)
    
    y_cpu = y.cpu()
    
    expected = x * torch.clamp(x + 3, 0, 6) / 6
    
    error = torch.abs(y_cpu - expected)
    max_error = error.max().item()
    mean_error = error.mean().item()
    
    print(f"输入形状: {x.shape}")
    print(f"最大误差: {max_error:.8f}")
    print(f"平均误差: {mean_error:.12f}")
    print(f"测试结果: {'通过'if max_error < 1e-4 else '失败'}")
    
    return True

if __name__ == "__main__":
    if not check_npu():
        exit(1)
    test_aclnn_hard_swish()
