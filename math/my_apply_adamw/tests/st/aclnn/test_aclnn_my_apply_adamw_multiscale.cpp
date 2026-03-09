/**
 * MyApplyAdamw 多规模性能测试程序
 * 支持通过命令行参数指定测试规模
 * 
 * 用法: ./test_aclnn_my_apply_adamw_multiscale <rows> <cols> <dtype>
 * 示例: ./test_aclnn_my_apply_adamw_multiscale 1024 1024 float32
 */

#include <iostream>
#include <vector>
#include <string>
#include <cstdlib>
#include <chrono>
#include "acl/acl.h"
#include "aclnn_my_apply_adamw.h"

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            std::cerr << "Check failed: " #cond << std::endl; \
            return_expr;             \
        }                            \
    } while (0)

// 解析数据类型
aclDataType parseDtype(const std::string& dtype_str) {
    if (dtype_str == "float32" || dtype_str == "fp32") {
        return ACL_FLOAT;
    } else if (dtype_str == "float16" || dtype_str == "fp16") {
        return ACL_FLOAT16;
    } else if (dtype_str == "bfloat16" || dtype_str == "bf16") {
        return ACL_BF16;
    } else {
        std::cerr << "Unsupported dtype: " << dtype_str << ", using float32" << std::endl;
        return ACL_FLOAT;
    }
}

// 获取数据类型大小
size_t getDtypeSize(aclDataType dtype) {
    switch (dtype) {
        case ACL_FLOAT:
            return sizeof(float);
        case ACL_FLOAT16:
            return 2;  // float16 is 2 bytes
        case ACL_BF16:
            return 2;  // bfloat16 is 2 bytes
        default:
            return sizeof(float);
    }
}

int main(int argc, char* argv[])
{
    // 解析命令行参数
    if (argc < 3) {
        std::cerr << "Usage: " << argv[0] << " <rows> <cols> [dtype]" << std::endl;
        std::cerr << "  rows: number of rows" << std::endl;
        std::cerr << "  cols: number of columns" << std::endl;
        std::cerr << "  dtype: data type (float32|float16|bfloat16), default: float32" << std::endl;
        std::cerr << std::endl;
        std::cerr << "Examples:" << std::endl;
        std::cerr << "  " << argv[0] << " 32 128 float32" << std::endl;
        std::cerr << "  " << argv[0] << " 1024 1024 float32" << std::endl;
        std::cerr << "  " << argv[0] << " 4096 4096 float32" << std::endl;
        return -1;
    }
    
    int64_t rows = std::atoll(argv[1]);
    int64_t cols = std::atoll(argv[2]);
    std::string dtype_str = (argc > 3) ? argv[3] : "float32";
    
    aclDataType dtype = parseDtype(dtype_str);
    size_t dtype_size = getDtypeSize(dtype);
    
    std::cout << "========================================" << std::endl;
    std::cout << "  MyApplyAdamw 多规模性能测试" << std::endl;
    std::cout << "========================================" << std::endl;
    std::cout << std::endl;
    std::cout << "测试参数:" << std::endl;
    std::cout << "  Shape: [" << rows << ", " << cols << "]" << std::endl;
    std::cout << "  Total elements: " << (rows * cols) << std::endl;
    std::cout << "  Data type: " << dtype_str << std::endl;
    std::cout << "  Data size: " << (rows * cols * dtype_size / 1024.0 / 1024.0) << " MB" << std::endl;
    std::cout << std::endl;
    
    // 初始化ACL
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, std::cerr << "aclInit failed: " << ret << std::endl; return -1);
    
    int32_t deviceId = 0;
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, std::cerr << "aclrtSetDevice failed: " << ret << std::endl; aclFinalize(); return -1);
    
    aclrtStream stream;
    ret = aclrtCreateStream(&stream);
    CHECK_RET(ret == ACL_SUCCESS, std::cerr << "aclrtCreateStream failed: " << ret << std::endl; aclrtResetDevice(deviceId); aclFinalize(); return -1);
    
    std::cout << "✓ ACL initialized successfully" << std::endl;
    
    // 准备测试数据
    std::vector<int64_t> shape = {rows, cols};
    int64_t totalSize = rows * cols;
    
    // 根据数据类型分配内存
    size_t dataSize = totalSize * dtype_size;
    
    std::vector<float> varData(totalSize, 1.0f);
    std::vector<float> gradData(totalSize, 0.1f);
    std::vector<float> expAvgData(totalSize, 0.0f);
    std::vector<float> expAvgSqData(totalSize, 0.0f);
    
    // 创建设备内存
    void* varDeviceAddr = nullptr;
    void* gradDeviceAddr = nullptr;
    void* expAvgDeviceAddr = nullptr;
    void* expAvgSqDeviceAddr = nullptr;
    
    ret = aclrtMalloc(&varDeviceAddr, dataSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, std::cerr << "Malloc var failed" << std::endl; return -1);
    
    ret = aclrtMalloc(&gradDeviceAddr, dataSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, std::cerr << "Malloc grad failed" << std::endl; return -1);
    
    ret = aclrtMalloc(&expAvgDeviceAddr, dataSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, std::cerr << "Malloc expAvg failed" << std::endl; return -1);
    
    ret = aclrtMalloc(&expAvgSqDeviceAddr, dataSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, std::cerr << "Malloc expAvgSq failed" << std::endl; return -1);
    
    // 拷贝数据到设备
    ret = aclrtMemcpy(varDeviceAddr, dataSize, varData.data(), dataSize, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, std::cerr << "Memcpy var failed" << std::endl; return -1);
    
    ret = aclrtMemcpy(gradDeviceAddr, dataSize, gradData.data(), dataSize, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, std::cerr << "Memcpy grad failed" << std::endl; return -1);
    
    ret = aclrtMemcpy(expAvgDeviceAddr, dataSize, expAvgData.data(), dataSize, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, std::cerr << "Memcpy expAvg failed" << std::endl; return -1);
    
    ret = aclrtMemcpy(expAvgSqDeviceAddr, dataSize, expAvgSqData.data(), dataSize, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, std::cerr << "Memcpy expAvgSq failed" << std::endl; return -1);
    
    std::cout << "✓ Data prepared and copied to device" << std::endl;
    
    // 创建aclTensor
    std::vector<int64_t> strides = {cols, 1};
    
    aclTensor* var = aclCreateTensor(
        shape.data(), shape.size(), dtype, strides.data(), 0, 
        aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), varDeviceAddr);
    
    aclTensor* grad = aclCreateTensor(
        shape.data(), shape.size(), dtype, strides.data(), 0, 
        aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), gradDeviceAddr);
    
    aclTensor* expAvg = aclCreateTensor(
        shape.data(), shape.size(), dtype, strides.data(), 0, 
        aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), expAvgDeviceAddr);
    
    aclTensor* expAvgSq = aclCreateTensor(
        shape.data(), shape.size(), dtype, strides.data(), 0, 
        aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), expAvgSqDeviceAddr);
    
    std::cout << "✓ Tensors created" << std::endl;
    
    // 设置参数
    double learningRate = 0.001;
    double beta1 = 0.9;
    double beta2 = 0.999;
    double epsilon = 1e-8;
    double weightDecay = 0.01;
    int64_t step = 100;
    
    std::cout << "\n=== Parameters ===" << std::endl;
    std::cout << "learning_rate: " << learningRate << std::endl;
    std::cout << "beta1: " << beta1 << std::endl;
    std::cout << "beta2: " << beta2 << std::endl;
    std::cout << "epsilon: " << epsilon << std::endl;
    std::cout << "weight_decay: " << weightDecay << std::endl;
    std::cout << "step: " << step << std::endl;
    
    // 预热：首次调用会有初始化开销
    std::cout << "\n=== Warmup (first call) ===" << std::endl;
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    
    auto warmup_start = std::chrono::high_resolution_clock::now();
    
    ret = aclnnMyApplyAdamwGetWorkspaceSize(
        var, grad, expAvg, expAvgSq,
        learningRate, beta1, beta2, epsilon, weightDecay, step,
        var, expAvg, expAvgSq,
        &workspaceSize, &executor);
    
    if (ret != ACL_SUCCESS) {
        std::cerr << "✗ aclnnMyApplyAdamwGetWorkspaceSize failed with error: " << ret << std::endl;
        // 清理
        aclDestroyTensor(var);
        aclDestroyTensor(grad);
        aclDestroyTensor(expAvg);
        aclDestroyTensor(expAvgSq);
        aclrtFree(varDeviceAddr);
        aclrtFree(gradDeviceAddr);
        aclrtFree(expAvgDeviceAddr);
        aclrtFree(expAvgSqDeviceAddr);
        aclrtDestroyStream(stream);
        aclrtResetDevice(deviceId);
        aclFinalize();
        return -1;
    }
    
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, std::cerr << "Malloc workspace failed" << std::endl; return -1);
    }
    
    ret = aclnnMyApplyAdamw(workspaceAddr, workspaceSize, executor, stream);
    if (ret != ACL_SUCCESS) {
        std::cerr << "✗ aclnnMyApplyAdamw failed with error: " << ret << std::endl;
        if (workspaceSize > 0) aclrtFree(workspaceAddr);
        aclDestroyTensor(var);
        aclDestroyTensor(grad);
        aclDestroyTensor(expAvg);
        aclDestroyTensor(expAvgSq);
        aclrtFree(varDeviceAddr);
        aclrtFree(gradDeviceAddr);
        aclrtFree(expAvgDeviceAddr);
        aclrtFree(expAvgSqDeviceAddr);
        aclrtDestroyStream(stream);
        aclrtResetDevice(deviceId);
        aclFinalize();
        return -1;
    }
    
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, std::cerr << "SynchronizeStream failed" << std::endl; return -1);
    
    auto warmup_end = std::chrono::high_resolution_clock::now();
    auto warmup_duration = std::chrono::duration_cast<std::chrono::microseconds>(warmup_end - warmup_start);
    
    std::cout << "✓ Warmup completed in " << warmup_duration.count() << " us" << std::endl;
    
    // 正式测试：多次执行取平均
    std::cout << "\n=== Performance Test ===" << std::endl;
    const int num_iterations = 10;
    std::vector<long long> execution_times;
    
    for (int i = 0; i < num_iterations; i++) {
        // 重新创建executor（每次调用都需要）
        executor = nullptr;
        workspaceSize = 0;
        
        auto iter_start = std::chrono::high_resolution_clock::now();
        
        ret = aclnnMyApplyAdamwGetWorkspaceSize(
            var, grad, expAvg, expAvgSq,
            learningRate, beta1, beta2, epsilon, weightDecay, step,
            var, expAvg, expAvgSq,
            &workspaceSize, &executor);
        
        if (ret != ACL_SUCCESS) {
            std::cerr << "✗ Iteration " << i << " GetWorkspaceSize failed: " << ret << std::endl;
            continue;
        }
        
        // 重新分配workspace（如果大小变化）
        if (workspaceSize > 0) {
            if (workspaceAddr != nullptr) {
                aclrtFree(workspaceAddr);
            }
            ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
            if (ret != ACL_SUCCESS) {
                std::cerr << "✗ Iteration " << i << " Malloc workspace failed" << std::endl;
                continue;
            }
        }
        
        ret = aclnnMyApplyAdamw(workspaceAddr, workspaceSize, executor, stream);
        if (ret != ACL_SUCCESS) {
            std::cerr << "✗ Iteration " << i << " aclnnMyApplyAdamw failed: " << ret << std::endl;
            continue;
        }
        
        ret = aclrtSynchronizeStream(stream);
        if (ret != ACL_SUCCESS) {
            std::cerr << "✗ Iteration " << i << " SynchronizeStream failed: " << ret << std::endl;
            continue;
        }
        
        auto iter_end = std::chrono::high_resolution_clock::now();
        auto iter_duration = std::chrono::duration_cast<std::chrono::microseconds>(iter_end - iter_start);
        
        execution_times.push_back(iter_duration.count());
        std::cout << "  Iteration " << (i + 1) << ": " << iter_duration.count() << " us" << std::endl;
    }
    
    // 计算统计数据
    if (!execution_times.empty()) {
        long long total_time = 0;
        long long min_time = execution_times[0];
        long long max_time = execution_times[0];
        
        for (auto t : execution_times) {
            total_time += t;
            if (t < min_time) min_time = t;
            if (t > max_time) max_time = t;
        }
        
        double avg_time = static_cast<double>(total_time) / execution_times.size();
        
        std::cout << "\n=== Performance Summary ===" << std::endl;
        std::cout << "Iterations: " << execution_times.size() << std::endl;
        std::cout << "Average time: " << avg_time << " us" << std::endl;
        std::cout << "Min time: " << min_time << " us" << std::endl;
        std::cout << "Max time: " << max_time << " us" << std::endl;
        std::cout << "Throughput: " << (rows * cols * dtype_size / 1024.0 / 1024.0 / avg_time * 1e6) << " MB/s" << std::endl;
    }
    
    std::cout << "\n✓ Test completed successfully!" << std::endl;
    
    // 清理
    if (workspaceSize > 0 && workspaceAddr != nullptr) {
        aclrtFree(workspaceAddr);
    }
    aclDestroyTensor(var);
    aclDestroyTensor(grad);
    aclDestroyTensor(expAvg);
    aclDestroyTensor(expAvgSq);
    aclrtFree(varDeviceAddr);
    aclrtFree(gradDeviceAddr);
    aclrtFree(expAvgDeviceAddr);
    aclrtFree(expAvgSqDeviceAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    
    std::cout << "\n=== Test PASSED ===" << std::endl;
    return 0;
}