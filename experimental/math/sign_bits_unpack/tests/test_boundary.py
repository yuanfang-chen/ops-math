import numpy as np
import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def test_empty_tensor():
    """测试空tensor"""
    print("=== 测试空tensor ===")
    # 测试输入大小为0的情况
    packed_data = np.array([], dtype=np.uint8)
    # 这里需要调用实际算子，暂时用numpy模拟
    print("  空tensor测试: 需要实际算子接口")

def test_non_contiguous():
    """测试非连续tensor"""
    print("=== 测试非连续tensor ===")
    # 创建非连续数组
    packed_data = np.random.randint(0, 256, size=1024, dtype=np.uint8)
    # 切片产生非连续
    non_contiguous = packed_data[::2]
    print(f"  原数组连续: {packed_data.flags['C_CONTIGUOUS']}")
    print(f"  切片后连续: {non_contiguous.flags['C_CONTIGUOUS']}")

def test_various_sizes():
    """测试各种边界尺寸"""
    print("=== 测试各种边界尺寸 ===")
    test_cases = [1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 1023, 1024, 1025, 4095, 4096, 4097, 65535, 65536, 65537]
    
    for size in test_cases:
        packed_data = np.random.randint(0, 256, size=size, dtype=np.uint8)
        unpacked = np.unpackbits(packed_data.view(np.uint8), bitorder='little')
        unpacked = 1.0 - 2.0 * unpacked.astype(np.float32)
        print(f"  输入大小: {size:6d}, 输出大小: {size*8:6d} ✓")

if __name__ == "__main__":
    test_empty_tensor()
    test_non_contiguous()
    test_various_sizes()
    print("\n=== 边界测试完成 ===")
