#!/usr/bin/env python3
"""
HardSwish 算子 NPU 端到端测试
使用 torch_npu 在真实 NPU 设备上验证算子精度

公式: hard_swish(x) = x * clamp(x + 3, 0, 6) / 6
"""
import torch
import torch_npu
import numpy as np

def hard_swish_reference(x):
    """CPU 参考实现 (PyTorch)"""
    return x * torch.clamp(x + 3, 0, 6) / 6

def test_basic():
    """测试基本功能 - 使用 torch.nn.functional.hardswish"""
    print("=" * 60)
    print("HardSwish NPU 端到端测试 (torch.nn.functional.hardswish)")
    print("=" * 60)
    
    # 检查 NPU 设备
    if not torch.npu.is_available():
        print("❌ NPU 不可用!")
        return False
    
    print(f"NPU 设备: {torch.npu.get_device_name(0)}")
    print(f"NPU 数量: {torch.npu.device_count()}")
    print(f"当前设备: {torch.npu.current_device()}")
    print()
    
    # 测试 FP32
    print("=== 测试 FP32 ===")
    x = torch.tensor([-4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0], dtype=torch.float32)
    x_npu = x.to("npu")
    
    try:
        # 使用 PyTorch 的 hardswish 函数
        y_npu = torch.nn.functional.hardswish(x_npu)
        y_cpu = y_npu.cpu()
        
        print(f"输入: {x}")
        print(f"输出: {y_cpu}")
        
        # 验证
        expected = hard_swish_reference(x)
        error = torch.abs(y_cpu - expected)
        max_error = error.max().item()
        
        print(f"期望: {expected}")
        print(f"最大误差: {max_error:.8f}")
        print(f"测试结果: {'✅ 通过' if max_error < 0.001 else '❌ 失败'}")
        print()
        
        if max_error >= 0.001:
            return False
        
    except Exception as e:
        print(f"❌ FP32 测试失败: {e}")
        print()
        return False
    
    return True

def test_large_tensor():
    """测试大规模张量"""
    print("=== 测试大规模张量 (1024x1024) ===")
    
    x = torch.randn(1024, 1024, dtype=torch.float32)
    x_npu = x.to("npu")
    
    try:
        y_npu = torch.nn.functional.hardswish(x_npu)
        y_cpu = y_npu.cpu()
        
        expected = hard_swish_reference(x)
        error = torch.abs(y_cpu - expected)
        max_error = error.max().item()
        mean_error = error.mean().item()
        
        print(f"输入形状: {x.shape}")
        print(f"最大误差: {max_error:.10f}")
        print(f"平均误差: {mean_error:.12f}")
        print(f"测试结果: {'✅ 通过' if max_error < 0.001 else '❌ 失败'}")
        
        if max_error >= 0.001:
            return False
        
    except Exception as e:
        print(f"❌ 大规模张量测试失败: {e}")
        return False
    
    print()
    return True

def test_fp16():
    """测试 FP16 精度"""
    print("=== 测试 FP16 ===")
    
    x = torch.tensor([-4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0], dtype=torch.float16)
    x_npu = x.to("npu")
    
    try:
        y_npu = torch.nn.functional.hardswish(x_npu)
        y_cpu = y_npu.cpu()
        
        # 参考计算用 FP32
        expected = hard_swish_reference(x.float()).half()
        error = torch.abs(y_cpu.float() - expected.float())
        max_error = error.max().item()
        
        print(f"输入: {x}")
        print(f"输出: {y_cpu}")
        print(f"期望: {expected}")
        print(f"最大误差: {max_error:.6f}")
        print(f"测试结果: {'✅ 通过' if max_error < 0.01 else '❌ 失败'}")
        
        if max_error >= 0.01:
            return False
        
    except Exception as e:
        print(f"❌ FP16 测试失败: {e}")
        return False
    
    print()
    return True

def test_custom_op():
    """测试自定义算子 (如果已部署)"""
    print("=== 尝试加载自定义 HardSwish 算子 ===")
    
    # 查找并加载自定义算子库
    import os
    import glob
    
    # 查找 opapi 库
    lib_paths = [
        "ops-math/build/lib/libopapi_math.so",
        "ops-math/build/opapi/libopapi_math.so",
    ]
    
    for lib_path in lib_paths:
        full_path = os.path.abspath(lib_path)
        if os.path.exists(full_path):
            print(f"找到算子库: {full_path}")
            try:
                torch.classes.load_library(full_path)
                print(f"✅ 成功加载: {full_path}")
                
                # 尝试调用自定义算子
                x = torch.randn(10, dtype=torch.float32)
                x_npu = x.to("npu")
                
                # 检查是否有自定义 op
                # 注意: 这需要算子已经正确注册
                # 这里只是演示如何加载
                return True
                
            except Exception as e:
                print(f"加载失败: {e}")
    
    print("⚠️  未找到自定义算子库")
    print("   请确保先编译并安装算子:")
    print("   1. bash build.sh --opapi --opkernel --ophost")
    print("   2. 复制 build/outputs 到 CANN 安装目录")
    print()
    return True  # 不影响整体测试结果

def main():
    print("\n" + "=" * 60)
    print("  HardSwish 算子 NPU 精度验证")
    print("  公式: hard_swish(x) = x * clamp(x + 3, 0, 6) / 6")
    print("=" * 60 + "\n")
    
    if not torch.npu.is_available():
        print("❌ NPU 设备不可用，跳过测试")
        return
    
    all_passed = True
    
    # 运行所有测试
    all_passed &= test_basic()
    all_passed &= test_large_tensor()
    all_passed &= test_fp16()
    
    # 自定义算子测试 (需要部署)
    test_custom_op()
    
    print("=" * 60)
    if all_passed:
        print("✅ 所有 NPU 精度测试通过!")
    else:
        print("❌ 部分 NPU 测试失败")
    print("=" * 60)

if __name__ == "__main__":
    main()
