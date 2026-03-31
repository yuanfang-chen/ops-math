
#include <iostream>
#include <fstream>
#include <vector>
#include <chrono>
#include <acl/acl.h>
#include <aclnnop/aclnn_sign_bits_unpack.h>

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
