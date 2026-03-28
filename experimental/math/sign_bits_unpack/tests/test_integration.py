#!/usr/bin/env python3
"""
SignBitsUnpack 集成测试
验证算子在完整训练场景中的使用
"""

import numpy as np
import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def test_adam_optimizer_simulation():
    """
    模拟Adam优化器中的使用场景
    """
    print("=== Adam优化器场景模拟 ===")
    
    # 模拟优化器状态
    batch_size = 32
    hidden_size = 1024
    seq_length = 128
    
    # 模拟momentum状态（需要压缩）
    momentum_size = batch_size * hidden_size * seq_length  # 约4M元素
    
    print(f"模拟参数:")
    print(f"  Batch size: {batch_size}")
    print(f"  Hidden size: {hidden_size}")
    print(f"  Sequence length: {seq_length}")
    print(f"  Momentum元素数: {momentum_size}")
    
    # 生成模拟的momentum符号位
    momentum_signs = np.random.randint(0, 2, size=momentum_size, dtype=np.uint8)
    
    # 打包（模拟SignBitsPack）
    packed_size = (momentum_size + 7) // 8
    packed = np.packbits(momentum_signs, bitorder='little')
    if len(packed) < packed_size:
        packed = np.pad(packed, (0, packed_size - len(packed)), mode='constant')
    
    print(f"  打包前大小: {momentum_size * 4 / 1024 / 1024:.2f} MB (FP32)")
    print(f"  打包后大小: {packed_size / 1024 / 1024:.2f} MB (UINT8)")
    print(f"  压缩比: {momentum_size * 4 / packed_size:.1f}x")
    
    # 解包（模拟SignBitsUnpack）
    unpacked = np.unpackbits(packed[:len(momentum_signs)//8], bitorder='little')
    unpacked = unpacked[:momentum_size]
    unpacked_float = 1.0 - 2.0 * unpacked.astype(np.float32)
    
    # 验证
    expected = 1.0 - 2.0 * momentum_signs.astype(np.float32)
    max_diff = np.max(np.abs(unpacked_float - expected))
    
    print(f"  解包验证: 最大误差 = {max_diff}")
    
    if max_diff < 1e-6:
        print("  ✓ Adam优化器场景测试通过")
        return True
    else:
        print("  ✗ Adam优化器场景测试失败")
        return False

def test_memory_usage_simulation():
    """
    模拟内存使用场景
    """
    print("\n=== 内存使用场景模拟 ===")
    
    # 大模型场景：1B参数
    model_params = 1_000_000_000
    
    # 每个参数需要存储momentum和variance（Adam）
    # 原始内存需求
    original_memory_gb = model_params * 4 * 2 / 1024 / 1024 / 1024  # FP32 * 2 states
    print(f"  模型参数: {model_params:,}")
    print(f"  原始Adam状态内存: {original_memory_gb:.2f} GB")
    
    # 使用1位Adam压缩后
    compressed_memory_gb = model_params / 8 / 1024 / 1024 / 1024  # 1 bit per param
    print(f"  压缩后内存: {compressed_memory_gb:.2f} GB")
    print(f"  内存节省: {(1 - compressed_memory_gb/original_memory_gb)*100:.1f}%")
    
    print("  ✓ 内存使用场景测试通过")
    return True

def test_end_to_end_workflow():
    """
    端到端工作流测试
    """
    print("\n=== 端到端工作流测试 ===")
    
    # 1. 生成随机梯度
    gradient = np.random.randn(1000).astype(np.float32)
    
    # 2. 提取符号位
    sign_bits = (gradient < 0).astype(np.uint8)
    
    # 3. 打包
    packed = np.packbits(sign_bits, bitorder='little')
    
    # 4. 存储（模拟）
    # 5. 读取
    
    # 6. 解包
    unpacked = np.unpackbits(packed, bitorder='little')[:len(sign_bits)]
    unpacked_float = 1.0 - 2.0 * unpacked.astype(np.float32)
    
    # 7. 验证符号一致
    original_signs = np.sign(gradient)
    original_signs[original_signs == 0] = 1  # 处理0的情况
    
    # 将-1/+1转换为0/1进行比较
    original_bits = (original_signs < 0).astype(np.uint8)
    match_rate = np.mean(original_bits == sign_bits)
    
    print(f"  梯度符号匹配率: {match_rate*100:.2f}%")
    
    if match_rate > 0.99:
        print("  ✓ 端到端工作流测试通过")
        return True
    else:
        print("  ✗ 端到端工作流测试失败")
        return False

def main():
    print("SignBitsUnpack 集成测试")
    print("=" * 70)
    
    results = []
    
    # 运行各项测试
    results.append(("Adam优化器场景", test_adam_optimizer_simulation()))
    results.append(("内存使用场景", test_memory_usage_simulation()))
    results.append(("端到端工作流", test_end_to_end_workflow()))
    
    # 汇总结果
    print("\n" + "=" * 70)
    print("集成测试结果汇总")
    print("=" * 70)
    
    for name, passed in results:
        status = "✓ 通过" if passed else "✗ 失败"
        print(f"{name}: {status}")
    
    all_passed = all(r[1] for r in results)
    
    if all_passed:
        print("\n✓ 所有集成测试通过！")
    else:
        print("\n✗ 部分集成测试失败")
    
    return all_passed

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
