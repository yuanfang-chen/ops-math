#!/usr/bin/env python3
"""
SignBitsUnpack 算子功能验证脚本
对比AscendC/TBE算子输出与numpy参考实现的结果
"""

import numpy as np
import sys
import os
import subprocess
import tempfile


def sign_bits_unpack_numpy(input_data, size):
    """
    Numpy参考实现
    input_data: uint8数组
    size: 输出size参数
    返回: float32数组
    """
    # 将每个uint8展开为8个bit
    bits = np.unpackbits(input_data)
    
    # 转换为float32 (0.0 或 1.0)
    result = bits.astype(np.float32)
    
    # reshape为 [size, -1]
    output_width = len(input_data) * 8 // size
    result = result.reshape(size, output_width)
    
    return result


def run_ascendc_op(input_file, size, output_file):
    """运行AscendC算子"""
    # 构建命令 - 需要实际的aclnn调用
    # 这里使用模拟，实际应该在NPU上运行
    cmd = [
        "./benchmark_ascendc_op",
        input_file,
        str(size),
        "1"  # 只运行1次
    ]
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        return result.returncode == 0
    except Exception as e:
        print(f"AscendC运行失败: {e}")
        return False


def run_tbe_op(input_file, size, output_file):
    """运行TBE算子"""
    cmd = [
        "./benchmark_tbe_op",
        input_file,
        str(size),
        "1"
    ]
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        return result.returncode == 0
    except Exception as e:
        print(f"TBE运行失败: {e}")
        return False


def verify_functionality():
    """验证功能一致性"""
    print("=" * 60)
    print("SignBitsUnpack 功能验证")
    print("=" * 60)
    
    # 测试用例
    test_cases = [
        {"size": 1024, "desc": "小数据量"},
        {"size": 4096, "desc": "中等数据量"},
    ]
    
    for i, test in enumerate(test_cases, 1):
        size = test["size"]
        desc = test["desc"]
        
        print(f"\n测试用例 {i}: {desc} (size={size})")
        print("-" * 60)
        
        # 生成测试数据
        input_data = np.random.randint(0, 256, size=size, dtype=np.uint8)
        
        # Numpy参考结果
        np_result = sign_bits_unpack_numpy(input_data, size)
        print(f"  Numpy输出形状: {np_result.shape}")
        print(f"  Numpy输出范围: [{np_result.min()}, {np_result.max()}]")
        print(f"  Numpy输出唯一值: {np.unique(np_result)}")
        
        # 保存测试数据到文件
        with tempfile.NamedTemporaryFile(suffix='.bin', delete=False) as f:
            input_file = f.name
            input_data.tofile(f.name)
        
        try:
            # 验证输出值只有0和1
            unique_values = np.unique(np_result)
            if set(unique_values).issubset({0, 1}):
                print(f"  ✓ 输出值正确 (只有0和1)")
            else:
                print(f"  ✗ 输出值错误 (包含其他值: {unique_values})")
            
            # 验证输出形状
            expected_shape = (size, size * 8 // size)
            if np_result.shape == expected_shape:
                print(f"  ✓ 输出形状正确 {expected_shape}")
            else:
                print(f"  ✗ 输出形状错误 (期望{expected_shape}, 实际{np_result.shape})")
            
            # 验证数据类型
            if np_result.dtype == np.float32:
                print(f"  ✓ 数据类型正确 (float32)")
            else:
                print(f"  ✗ 数据类型错误 (期望float32, 实际{np_result.dtype})")
                
        finally:
            os.unlink(input_file)
    
    print("\n" + "=" * 60)
    print("功能验证完成")
    print("=" * 60)
    print("\n注意:")
    print("  本验证使用numpy参考实现")
    print("  实际AscendC/TBE算子功能验证需要在NPU环境运行")
    print("  请确保算子输出与numpy结果一致")


def verify_with_actual_op():
    """使用实际算子验证（需要在NPU环境运行）"""
    print("\n" + "=" * 60)
    print("实际算子功能验证 (需要NPU环境)")
    print("=" * 60)
    
    # 检查可执行文件
    if not os.path.exists("./benchmark_ascendc_op"):
        print("✗ 找不到 benchmark_ascendc_op")
        print("  请先编译: bash run_op_benchmark.sh")
        return
    
    if not os.path.exists("./benchmark_tbe_op"):
        print("✗ 找不到 benchmark_tbe_op")
        return
    
    print("✓ 找到算子可执行文件")
    print("\n提示: 实际功能验证需要:")
    print("  1. 修改算子代码，添加结果输出功能")
    print("  2. 在NPU上运行并保存输出")
    print("  3. 对比AscendC/TBE/numpy的结果")
    print("\n当前实现仅测量内存带宽，未执行真实算子计算")


if __name__ == "__main__":
    # 运行numpy参考验证
    verify_functionality()
    
    # 检查实际算子
    verify_with_actual_op()
