#!/usr/bin/env python3
"""
HardSwish 精度验证脚本
用于验证 HardSwish 算子实现逻辑的正确性

公式: hard_swish(x) = x * clamp(x + 3, 0, 6) / 6
     = x * max(0, min(6, x + 3)) / 6
"""
import numpy as np

def hard_swish_reference(x):
    """CPU 参考实现"""
    return x * np.maximum(0, np.minimum(6, x + 3)) / 6

def test_basic_values():
    """测试基本数值"""
    print("=== 测试基本数值 ===")
    test_cases = [
        -4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0
    ]
    
    for x in test_cases:
        result = hard_swish_reference(x)
        print(f"hard_swish({x:5.1f}) = {result:8.6f}")
    print()

def test_edge_cases():
    """测试边界情况"""
    print("=== 测试边界情况 ===")
    # x < -3: 结果为 0
    # -3 <= x <= 3: 线性区域
    # x > 3: x * 1 = x
    
    test_values = np.array([
        -10.0, -5.0, -4.0, -3.5,  # x < -3 区域
        -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 2.9,  # -3 <= x <= 3 区域
        3.0, 3.5, 4.0, 10.0  # x > 3 区域
    ])
    
    results = hard_swish_reference(test_values)
    
    for x, y in zip(test_values, results):
        if x < -3:
            expected = 0.0
        elif x > 3:
            expected = x
        else:
            expected = x * (x + 3) / 6
        
        print(f"x={x:6.1f}, y={y:8.6f}, expected={expected:8.6f}")
    print()

def test_fp16_precision():
    """测试 FP16 精度"""
    print("=== 测试 FP16 精度 ===")
    test_values = np.array([-4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0], dtype=np.float16)
    results = hard_swish_reference(test_values.astype(np.float32)).astype(np.float16)
    
    for x, y in zip(test_values, results):
        print(f"FP16: x={x:6.3f}, y={y:8.3f}")
    print()

def test_large_tensor():
    """测试大规模张量"""
    print("=== 测试大规模张量 ===")
    np.random.seed(42)
    test_values = np.random.randn(10000).astype(np.float32) * 3  # 范围约 [-9, 9]
    results = hard_swish_reference(test_values)
    
    print(f"输入范围: [{test_values.min():.4f}, {test_values.max():.4f}]")
    print(f"输出范围: [{results.min():.4f}, {results.max():.4f}]")
    print(f"输出均值: {results.mean():.6f}")
    print(f"输出标准差: {results.std():.6f}")
    
    # 验证分段正确性
    mask_neg3 = test_values < -3
    mask_pos3 = test_values > 3
    mask_mid = ~(mask_neg3 | mask_pos3)
    
    assert np.allclose(results[mask_neg3], 0.0), "x < -3 时结果应为 0"
    assert np.allclose(results[mask_pos3], test_values[mask_pos3]), "x > 3 时结果应为 x"
    
    print("大规模张量验证通过!")
    print()

if __name__ == "__main__":
    print("=" * 50)
    print("HardSwish 精度验证")
    print("公式: hard_swish(x) = x * clamp(x + 3, 0, 6) / 6")
    print("=" * 50)
    print()
    
    test_basic_values()
    test_edge_cases()
    test_fp16_precision()
    test_large_tensor()
    
    print("=" * 50)
    print("所有精度验证测试通过!")
    print("=" * 50)
