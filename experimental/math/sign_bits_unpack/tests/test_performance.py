import numpy as np
import time
import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def benchmark_numpy(input_size, iterations=100):
    """NumPy实现的性能基准"""
    packed_data = np.random.randint(0, 256, size=input_size, dtype=np.uint8)
    
    # 预热
    for _ in range(10):
        unpacked = np.unpackbits(packed_data.view(np.uint8), bitorder='little')
        unpacked = 1.0 - 2.0 * unpacked.astype(np.float32)
    
    # 正式测试
    start = time.time()
    for _ in range(iterations):
        unpacked = np.unpackbits(packed_data.view(np.uint8), bitorder='little')
        unpacked = 1.0 - 2.0 * unpacked.astype(np.float32)
    end = time.time()
    
    elapsed_ms = (end - start) / iterations * 1000
    throughput_mb_s = (input_size / (1024*1024)) / ((end - start) / iterations)
    
    return elapsed_ms, throughput_mb_s

def test_performance():
    """性能测试"""
    print("=== SignBitsUnpack 性能测试 ===")
    print("对比NumPy实现（单线程CPU）")
    print("-" * 60)
    print(f"{'输入大小':>12} {'输出大小':>12} {'时间(ms)':>12} {'吞吐(MB/s)':>12}")
    print("-" * 60)
    
    test_sizes = [1024, 4096, 16384, 65536, 262144, 1048576, 4194304, 16777216]
    
    for size in test_sizes:
        elapsed_ms, throughput = benchmark_numpy(size, iterations=100 if size < 1000000 else 10)
        output_size = size * 8
        print(f"{size:>12} {output_size:>12} {elapsed_ms:>12.3f} {throughput:>12.2f}")
    
    print("-" * 60)
    print("注：以上为NumPy CPU单线程性能基准")
    print("实际Ascend C算子性能需要在NPU上测试")

if __name__ == "__main__":
    test_performance()
