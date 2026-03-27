
import numpy as np
import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def sign_bits_unpack_numpy(packed_data, output_dtype=np.float32):
    """
    NumPy实现的SignBitsUnpack，用于参考和验证
    
    Args:
        packed_data: uint8数组，形状为(N,)
        output_dtype: 输出数据类型
    
    Returns:
        unpacked_data: float数组，形状为(N*8,)
    """
    unpacked = np.unpackbits(packed_data.view(np.uint8), bitorder='little')
    unpacked = unpacked.astype(output_dtype)
    unpacked = 1.0 - 2.0 * unpacked
    return unpacked

def generate_test_data(input_size=1024):
    """
    生成测试数据
    
    Args:
        input_size: 输入数据大小（uint8元素个数）
    
    Returns:
        packed_data: 打包的uint8数据
        expected_unpacked: 期望的解包结果
    """
    bits = np.random.randint(0, 2, size=input_size * 8, dtype=np.uint8)
    packed_data = np.packbits(bits, bitorder='little')
    expected_unpacked = 1.0 - 2.0 * bits.astype(np.float32)
    return packed_data, expected_unpacked

def test_sign_bits_unpack():
    """
    测试SignBitsUnpack算子
    """
    print("=== SignBitsUnpack 测试 ===")
    
    test_sizes = [8, 64, 256, 1024, 4096]
    
    for size in test_sizes:
        print(f"\n测试输入大小: {size}")
        
        packed_data, expected = generate_test_data(size)
        
        result_fp32 = sign_bits_unpack_numpy(packed_data, output_dtype=np.float32)
        result_fp16 = sign_bits_unpack_numpy(packed_data, output_dtype=np.float16)
        
        max_diff_fp32 = np.max(np.abs(result_fp32 - expected))
        max_diff_fp16 = np.max(np.abs(result_fp16.astype(np.float32) - expected))
        
        print(f"  FP32最大误差: {max_diff_fp32}")
        print(f"  FP16最大误差: {max_diff_fp16}")
        
        if max_diff_fp32 < 1e-6 and max_diff_fp16 < 1e-3:
            print("  ✓ 测试通过")
        else:
            print("  ✗ 测试失败")
            return False
    
    print("\n=== 所有测试通过 ===")
    return True

if __name__ == "__main__":
    test_sign_bits_unpack()
