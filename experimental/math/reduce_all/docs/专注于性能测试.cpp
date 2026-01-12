/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * CANN Open Software License Agreement Version 2.0
 */

#include <iostream>
#include <vector>
#include <numeric>
#include <string>
#include <iomanip>
#include <chrono>
#include "acl/acl.h"
#include "aclnnop/aclnn_reduce_all.h"

// 测试用例结构
struct TestCase {
    std::string name;
    std::vector<int64_t> inputShape;
    std::vector<int64_t> reduceDims;
    bool keepDim;
};

// 性能结果结构
struct PerfResult {
    std::string name;
    int64_t inputElements;
    int64_t outputElements;
    double avgTimeMs;
    double minTimeMs;
    double maxTimeMs;
    double throughputGBps;
    bool success;
};

// ==================== 测试用例配置 ====================
std::vector<TestCase> testCases = {
    {"2D_AllAxis", {4, 3000000}, {0, 1}, false},
    {"2D_LastAxis", {4, 3000000}, {1}, false},
    {"3D_MiddleAxis", {4, 30000, 5}, {1}, false},
    {"3D_LastAxis", {4, 3, 5}, {2}, false},
    {"4D_Dim3", {2, 4, 500, 200}, {3}, false},
    {"4D_Dim23", {2, 4, 500, 200}, {2, 3}, false},
    {"4D_Dim1", {2, 4, 5, 2000}, {1}, false},
    {"4D_Dim2", {2, 400, 5, 2}, {2}, false},
    {"4D_Dim12", {2, 4, 5, 200}, {1, 2}, false},
    {"4D_Dim02", {2, 4, 5, 2}, {0, 2}, false},
    {"4D_Dim23_Large", {2, 4, 8, 1600000}, {2, 3}, false},
    {"4D_Dim1_Large", {200, 4, 8, 1600}, {1}, false},
    {"4D_Dim1_Small", {2, 4, 8, 8}, {1}, false},
    {"4D_Dim1_Small2", {2, 8, 8, 8}, {1}, false},
    {"4D_Dim2_Large", {2, 4, 800000, 16}, {2}, false},
    {"4D_Dim12_Large", {2, 4, 8, 160000}, {1, 2}, false},
    {"4D_Dim02_Med", {2, 4, 800, 16}, {0, 2}, false},
    {"8D_MultiDims", {2, 4, 8, 3, 8, 28, 18, 26}, {0, 2, 4, 6}, false},
};

// 性能测试配置
const int WARMUP_ITERATIONS = 3;
const int TEST_ITERATIONS = 10;
const int RUN_TEST_INDEX = -1;  // -1 表示运行所有
// =====================================================

int64_t calcTotalSize(const std::vector<int64_t>& shape) {
    if (shape.empty()) return 1;
    return std::accumulate(shape.begin(), shape.end(), 1LL, std::multiplies<int64_t>());
}

std::vector<int64_t> calcOutputShape(const std::vector<int64_t>& inputShape,
                                      const std::vector<int64_t>& reduceDims,
                                      bool keepDim) {
    std::vector<int64_t> outputShape;
    for (size_t i = 0; i < inputShape.size(); i++) {
        bool isReduceDim = false;
        for (auto dim : reduceDims) {
            int64_t actualDim = dim < 0 ? dim + inputShape.size() : dim;
            if (actualDim == static_cast<int64_t>(i)) {
                isReduceDim = true;
                break;
            }
        }
        if (isReduceDim) {
            if (keepDim) outputShape.push_back(1);
        } else {
            outputShape.push_back(inputShape[i]);
        }
    }
    if (outputShape.empty()) outputShape.push_back(1);
    return outputShape;
}

std::vector<int64_t> calcStrides(const std::vector<int64_t>& shape) {
    if (shape.empty()) return {1};
    std::vector<int64_t> strides(shape.size());
    int64_t stride = 1;
    for (int i = shape.size() - 1; i >= 0; i--) {
        strides[i] = stride;
        stride *= shape[i];
    }
    return strides;
}

std::string shapeToString(const std::vector<int64_t>& shape) {
    std::string result = "[";
    for (size_t i = 0; i < shape.size(); i++) {
        result += std::to_string(shape[i]);
        if (i < shape.size() - 1) result += ",";
    }
    return result + "]";
}

PerfResult runPerfTest(const TestCase& tc, aclrtStream stream) {
    PerfResult result;
    result.name = tc.name;
    result.success = false;
    
    std::vector<int64_t> outputShape = calcOutputShape(tc.inputShape, tc.reduceDims, tc.keepDim);
    std::vector<int64_t> inputStrides = calcStrides(tc.inputShape);
    std::vector<int64_t> outputStrides = calcStrides(outputShape);
    
    int64_t inputSize = calcTotalSize(tc.inputShape);
    int64_t outputSize = calcTotalSize(outputShape);
    
    result.inputElements = inputSize;
    result.outputElements = outputSize;
    
    // 分配设备内存
    void* inputDevAddr = nullptr;
    void* outputDevAddr = nullptr;
    aclrtMalloc(&inputDevAddr, inputSize * sizeof(int8_t), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&outputDevAddr, outputSize * sizeof(int8_t), ACL_MEM_MALLOC_HUGE_FIRST);
    
    // 创建 Tensor
    aclTensor* inputTensor = aclCreateTensor(
        tc.inputShape.data(), tc.inputShape.size(), ACL_INT8,
        inputStrides.data(), 0, ACL_FORMAT_ND,
        tc.inputShape.data(), tc.inputShape.size(), inputDevAddr);
    
    aclTensor* outputTensor = aclCreateTensor(
        outputShape.data(), outputShape.size(), ACL_INT8,
        outputStrides.data(), 0, ACL_FORMAT_ND,
        outputShape.data(), outputShape.size(), outputDevAddr);
    
    aclIntArray* dims = aclCreateIntArray(tc.reduceDims.data(), tc.reduceDims.size());
    
    // 获取 workspace
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    void* workspaceAddr = nullptr;
    
    auto ret = aclnnReduceAllGetWorkspaceSize(inputTensor, dims, tc.keepDim, outputTensor, &workspaceSize, &executor);
    if (ret != 0) {
        std::cerr << "[错误] " << tc.name << " GetWorkspaceSize 失败: " << ret << std::endl;
        goto cleanup;
    }
    
    if (workspaceSize > 0) {
        aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    }
    
    // Warmup
    for (int i = 0; i < WARMUP_ITERATIONS; i++) {
        aclnnReduceAllGetWorkspaceSize(inputTensor, dims, tc.keepDim, outputTensor, &workspaceSize, &executor);
        aclnnReduceAll(workspaceAddr, workspaceSize, executor, stream);
        aclrtSynchronizeStream(stream);
    }
    
    // 性能测试
    {
        std::vector<double> times;
        times.reserve(TEST_ITERATIONS);
        
        for (int i = 0; i < TEST_ITERATIONS; i++) {
            aclnnReduceAllGetWorkspaceSize(inputTensor, dims, tc.keepDim, outputTensor, &workspaceSize, &executor);
            
            auto start = std::chrono::high_resolution_clock::now();
            aclnnReduceAll(workspaceAddr, workspaceSize, executor, stream);
            aclrtSynchronizeStream(stream);
            auto end = std::chrono::high_resolution_clock::now();
            
            double timeMs = std::chrono::duration<double, std::milli>(end - start).count();
            times.push_back(timeMs);
        }
        
        // 计算统计数据
        double sum = 0, minTime = times[0], maxTime = times[0];
        for (double t : times) {
            sum += t;
            if (t < minTime) minTime = t;
            if (t > maxTime) maxTime = t;
        }
        
        result.avgTimeMs = sum / TEST_ITERATIONS;
        result.minTimeMs = minTime;
        result.maxTimeMs = maxTime;
        result.throughputGBps = (inputSize * sizeof(int8_t)) / (result.avgTimeMs * 1e6);
        result.success = true;
    }
    
cleanup:
    aclDestroyTensor(inputTensor);
    aclDestroyTensor(outputTensor);
    aclDestroyIntArray(dims);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    aclrtFree(inputDevAddr);
    aclrtFree(outputDevAddr);
    
    return result;
}

void printPerfTable(const std::vector<PerfResult>& results) {
    std::cout << "\n" << std::string(120, '=') << std::endl;
    std::cout << "                              性能测试结果汇总" << std::endl;
    std::cout << std::string(120, '=') << std::endl;
    
    // 表头
    std::cout << std::left << std::setw(20) << "测试用例"
              << std::right << std::setw(15) << "输入元素数"
              << std::setw(12) << "输出元素数"
              << std::setw(12) << "平均(ms)"
              << std::setw(12) << "最小(ms)"
              << std::setw(12) << "最大(ms)"
              << std::setw(15) << "吞吐量(GB/s)"
              << std::setw(10) << "状态"
              << std::endl;
    std::cout << std::string(120, '-') << std::endl;
    
    // 数据行
    for (const auto& r : results) {
        std::cout << std::left << std::setw(20) << r.name
                  << std::right << std::setw(15) << r.inputElements
                  << std::setw(12) << r.outputElements;
        
        if (r.success) {
            std::cout << std::fixed << std::setprecision(4)
                      << std::setw(12) << r.avgTimeMs
                      << std::setw(12) << r.minTimeMs
                      << std::setw(12) << r.maxTimeMs
                      << std::setprecision(3)
                      << std::setw(15) << r.throughputGBps
                      << std::setw(10) << "OK";
        } else {
            std::cout << std::setw(12) << "-"
                      << std::setw(12) << "-"
                      << std::setw(12) << "-"
                      << std::setw(15) << "-"
                      << std::setw(10) << "FAIL";
        }
        std::cout << std::endl;
    }
    
    std::cout << std::string(120, '=') << std::endl;
    
    // 统计信息
    int successCount = 0;
    double totalAvgTime = 0;
    for (const auto& r : results) {
        if (r.success) {
            successCount++;
            totalAvgTime += r.avgTimeMs;
        }
    }
    
    std::cout << "测试配置: Warmup=" << WARMUP_ITERATIONS 
              << ", 迭代次数=" << TEST_ITERATIONS << std::endl;
    std::cout << "成功: " << successCount << "/" << results.size() 
              << ", 总平均耗时: " << std::fixed << std::setprecision(4) 
              << totalAvgTime << " ms" << std::endl;
    std::cout << std::string(120, '=') << std::endl;
}

int main() {
    // 初始化
    aclInit(nullptr);
    aclrtSetDevice(0);
    aclrtStream stream = nullptr;
    aclrtCreateStream(&stream);
    
    std::vector<PerfResult> results;
    
    std::cout << "开始性能测试..." << std::endl;
    std::cout << "Warmup 迭代: " << WARMUP_ITERATIONS << std::endl;
    std::cout << "测试迭代: " << TEST_ITERATIONS << std::endl;
    
    if (RUN_TEST_INDEX >= 0 && RUN_TEST_INDEX < static_cast<int>(testCases.size())) {
        std::cout << "\n运行测试 [" << RUN_TEST_INDEX << "]: " << testCases[RUN_TEST_INDEX].name << std::endl;
        results.push_back(runPerfTest(testCases[RUN_TEST_INDEX], stream));
    } else {
        for (size_t i = 0; i < testCases.size(); i++) {
            std::cout << "\r运行测试 [" << (i + 1) << "/" << testCases.size() << "]: " 
                      << std::left << std::setw(20) << testCases[i].name << std::flush;
            results.push_back(runPerfTest(testCases[i], stream));
        }
        std::cout << std::endl;
    }
    
    // 打印性能对比表格
    printPerfTable(results);
    
    // 清理
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
    
    return 0;
}