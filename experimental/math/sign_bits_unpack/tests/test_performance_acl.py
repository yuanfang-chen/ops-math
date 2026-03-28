#!/usr/bin/env python3
"""
SignBitsUnpack 算子性能测试
使用ACL接口调用算子，并通过msprof进行性能分析
"""

import numpy as np
import sys
import os
import time
import json

# 添加路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def sign_bits_unpack_numpy(packed_data, output_dtype=np.float32):
    """
    NumPy参考实现
    """
    unpacked = np.unpackbits(packed_data.view(np.uint8), bitorder='little')
    unpacked = unpacked.astype(output_dtype)
    unpacked = 1.0 - 2.0 * unpacked
    return unpacked

def benchmark_numpy(input_size, iterations=100):
    """
    NumPy性能基准测试
    """
    packed_data = np.random.randint(0, 256, size=input_size, dtype=np.uint8)
    
    # 预热
    for _ in range(10):
        _ = sign_bits_unpack_numpy(packed_data)
    
    # 正式测试
    start = time.time()
    for _ in range(iterations):
        _ = sign_bits_unpack_numpy(packed_data)
    end = time.time()
    
    elapsed_ms = (end - start) / iterations * 1000
    throughput_gb_s = (input_size / (1024*1024*1024)) / ((end - start) / iterations)
    
    return elapsed_ms, throughput_gb_s

def generate_test_data(input_size):
    """
    生成测试数据
    """
    # 生成随机bit数据
    bits = np.random.randint(0, 2, size=input_size * 8, dtype=np.uint8)
    # 打包为uint8
    packed_data = np.packbits(bits, bitorder='little')
    # 计算期望输出
    expected = 1.0 - 2.0 * bits.astype(np.float32)
    return packed_data, expected

def save_test_data_for_acl(test_cases, output_dir='./test_data'):
    """
    保存测试数据供ACL测试使用
    """
    os.makedirs(output_dir, exist_ok=True)
    
    test_data = {}
    for size in test_cases:
        packed_data, expected = generate_test_data(size)
        
        # 保存输入数据
        input_file = os.path.join(output_dir, f'input_{size}.bin')
        packed_data.tofile(input_file)
        
        # 保存期望输出
        output_file = os.path.join(output_dir, f'expected_{size}.bin')
        expected.tofile(output_file)
        
        test_data[size] = {
            'input_file': input_file,
            'output_file': output_file,
            'input_size': size,
            'output_size': size * 8
        }
    
    # 保存测试配置
    config_file = os.path.join(output_dir, 'test_config.json')
    with open(config_file, 'w') as f:
        json.dump(test_data, f, indent=2)
    
    print(f"测试数据已保存到: {output_dir}")
    return test_data

def run_numpy_benchmark():
    """
    运行NumPy基准测试
    """
    print("=" * 70)
    print("SignBitsUnpack 性能测试 - NumPy CPU基准")
    print("=" * 70)
    
    test_cases = [
        (1024, 1000),
        (4096, 1000),
        (16384, 500),
        (65536, 200),
        (262144, 100),
        (1048576, 50),
        (4194304, 20),
        (16777216, 10),
    ]
    
    results = []
    
    print(f"{'输入大小':>12} {'输出大小':>12} {'迭代次数':>10} {'时间(ms)':>12} {'吞吐(GB/s)':>12}")
    print("-" * 70)
    
    for size, iterations in test_cases:
        elapsed_ms, throughput = benchmark_numpy(size, iterations)
        output_size = size * 8
        
        results.append({
            'input_size': size,
            'output_size': output_size,
            'iterations': iterations,
            'elapsed_ms': elapsed_ms,
            'throughput_gb_s': throughput
        })
        
        print(f"{size:>12} {output_size:>12} {iterations:>10} {elapsed_ms:>12.3f} {throughput:>12.4f}")
    
    print("-" * 70)
    
    # 保存结果
    with open('numpy_benchmark_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    return results

def prepare_acl_test():
    """
    准备ACL测试数据和配置
    """
    print("\n" + "=" * 70)
    print("准备ACL测试数据")
    print("=" * 70)
    
    test_cases = [1024, 4096, 16384, 65536, 262144, 1048576, 4194304, 16777216]
    test_data = save_test_data_for_acl(test_cases)
    
    print("\n测试数据准备完成!")
    print("下一步: 使用msprof运行ACL算子性能测试")
    
    return test_data

def create_acl_test_cpp():
    """
    创建C++ ACL测试程序
    """
    cpp_code = '''
#include <iostream>
#include <fstream>
#include <vector>
#include <chrono>
#include <acl/acl.h>
#include <aclnn/aclnn_sign_bits_unpack.h>

// 读取二进制文件
std::vector<uint8_t> read_binary_file(const std::string& filename) {
    std::ifstream file(filename, std::ios::binary);
    if (!file) {
        throw std::runtime_error("Cannot open file: " + filename);
    }
    
    file.seekg(0, std::ios::end);
    size_t size = file.tellg();
    file.seekg(0, std::ios::beg);
    
    std::vector<uint8_t> data(size);
    file.read(reinterpret_cast<char*>(data.data()), size);
    return data;
}

// 性能测试函数
void benchmark_sign_bits_unpack(const std::string& input_file, int64_t size, int iterations) {
    // 读取输入数据
    auto input_data = read_binary_file(input_file);
    
    // ACL初始化
    aclInit(nullptr);
    int32_t deviceId = 0;
    aclrtSetDevice(deviceId);
    
    // 创建stream
    aclrtStream stream;
    aclrtCreateStream(&stream);
    
    // 分配设备内存
    size_t input_size = input_data.size();
    size_t output_size = input_data.size() * 8 * sizeof(float);  // FP32
    
    void* input_device = nullptr;
    void* output_device = nullptr;
    aclrtMalloc(&input_device, input_size, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&output_device, output_size, ACL_MEM_MALLOC_HUGE_FIRST);
    
    // 拷贝输入数据到设备
    aclrtMemcpy(input_device, input_size, input_data.data(), input_size, ACL_MEMCPY_HOST_TO_DEVICE);
    
    // 创建tensor描述
    aclTensor* input_tensor = nullptr;
    aclTensor* output_tensor = nullptr;
    
    std::vector<int64_t> input_shape = {size};
    std::vector<int64_t> output_shape = {size, 8};
    
    // 这里需要根据实际ACL接口创建tensor
    // input_tensor = aclCreateTensor(...);
    // output_tensor = aclCreateTensor(...);
    
    // 预热
    for (int i = 0; i < 10; ++i) {
        // aclnnSignBitsUnpack(input_tensor, size, ACL_FLOAT, output_tensor, stream);
    }
    aclrtSynchronizeStream(stream);
    
    // 正式测试
    auto start = std::chrono::high_resolution_clock::now();
    
    for (int i = 0; i < iterations; ++i) {
        // aclnnSignBitsUnpack(input_tensor, size, ACL_FLOAT, output_tensor, stream);
    }
    
    aclrtSynchronizeStream(stream);
    
    auto end = std::chrono::high_resolution_clock::now();
    auto elapsed_ms = std::chrono::duration<double, std::milli>(end - start).count() / iterations;
    
    std::cout << size << " " << size * 8 << " " << iterations << " " 
              << elapsed_ms << " " << (size / (1024.0 * 1024.0 * 1024.0)) / (elapsed_ms / 1000.0) << std::endl;
    
    // 清理
    aclrtFree(input_device);
    aclrtFree(output_device);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "Usage: " << argv[0] << " <input_file> <size> <iterations>" << std::endl;
        return 1;
    }
    
    std::string input_file = argv[1];
    int64_t size = std::stoll(argv[2]);
    int iterations = std::stoi(argv[3]);
    
    try {
        benchmark_sign_bits_unpack(input_file, size, iterations);
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
    
    return 0;
}
'''
    
    with open('benchmark_acl.cpp', 'w') as f:
        f.write(cpp_code)
    
    print("C++测试程序已生成: benchmark_acl.cpp")

def main():
    """
    主函数
    """
    print("SignBitsUnpack 算子性能测试工具")
    print("=" * 70)
    
    # 1. 运行NumPy基准测试
    numpy_results = run_numpy_benchmark()
    
    # 2. 准备ACL测试数据
    test_data = prepare_acl_test()
    
    # 3. 生成C++测试程序
    create_acl_test_cpp()
    
    print("\n" + "=" * 70)
    print("性能测试准备完成!")
    print("=" * 70)
    print("\n下一步操作:")
    print("1. 编译C++测试程序:")
    print("   g++ -o benchmark_acl benchmark_acl.cpp -I/usr/local/Ascend/ascend-toolkit/include -L/usr/local/Ascend/ascend-toolkit/lib64 -lascendcl -laclnn")
    print("\n2. 使用msprof运行性能测试:")
    print("   msprof --application=\"./benchmark_acl test_data/input_1024.bin 1024 100\" --output=./msprof_output")
    print("\n3. 查看性能报告:")
    print("   msprof --query=on --output=./msprof_output")

if __name__ == "__main__":
    main()
