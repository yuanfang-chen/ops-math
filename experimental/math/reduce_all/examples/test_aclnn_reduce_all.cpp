/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * CANN Open Software License Agreement Version 2.0
 */

#include <iostream>
#include <vector>
#include <numeric>
#include <string>
#include "acl/acl.h"
#include "aclnnop/aclnn_reduce_all.h"

// 测试用例结构
struct TestCase {
    std::string name;
    std::vector<int64_t> inputShape;
    std::vector<int64_t> reduceDims;
    std::vector<int64_t> expectedOutputShape;
    bool keepDim;
};

// ==================== 测试用例配置 ====================
std::vector<TestCase> testCases = {
    {"2D_AllAxis", {4, 3000000}, {0, 1}, {1}, false},
    {"2D_LastAxis", {4, 3000000}, {1}, {4}, false},
    {"3D_MiddleAxis", {4, 30000, 5}, {1}, {4, 5}, false},
    {"3D_LastAxis", {4, 3, 5}, {2}, {4, 3}, false},
    {"4D_Dim3", {2, 4, 500, 200}, {3}, {2, 4, 500}, false},
    {"4D_Dim23", {2, 4, 500, 200}, {2, 3}, {2, 4}, false},
    {"4D_Dim1", {2, 4, 5, 2000}, {1}, {2, 5, 2000}, false},
    {"4D_Dim2", {2, 400, 5, 2}, {2}, {2, 400, 2}, false},
    {"4D_Dim12", {2, 4, 5, 200}, {1, 2}, {2, 200}, false},
    {"4D_Dim02", {2, 4, 5, 2}, {0, 2}, {4, 2}, false},
    {"4D_Dim23_Large", {2, 4, 8, 1600000}, {2, 3}, {2, 4}, false},
    {"4D_Dim1_Large", {200, 4, 8, 1600}, {1}, {200, 8, 1600}, false},
    {"4D_Dim1_Small", {2, 4, 8, 8}, {1}, {2, 8, 8}, false},
    {"4D_Dim1_Small2", {2, 8, 8, 8}, {1}, {2, 8, 8}, false},
    {"4D_Dim2_Large", {2, 4, 800000, 16}, {2}, {2, 4, 16}, false},
    {"4D_Dim12_Large", {2, 4, 8, 160000}, {1, 2}, {2, 160000}, false},
    {"4D_Dim02_Med", {2, 4, 800, 16}, {0, 2}, {4, 16}, false},
    {"8D_MultiDims", {2, 4, 8, 3, 8, 28, 18, 26}, {0, 2, 4, 6}, {4, 3, 28, 26}, false},
};

// 选择要运行的测试用例索引，-1 表示运行所有
const int RUN_TEST_INDEX = -1;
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
            if (keepDim) {
                outputShape.push_back(1);
            }
        } else {
            outputShape.push_back(inputShape[i]);
        }
    }
    if (outputShape.empty()) {
        outputShape.push_back(1);
    }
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
        if (i < shape.size() - 1) result += ", ";
    }
    result += "]";
    return result;
}

bool runTestCase(const TestCase& tc, aclrtStream stream) {
    std::cout << "\n========== 测试: " << tc.name << " ==========" << std::endl;
    std::cout << "输入形状: " << shapeToString(tc.inputShape) << std::endl;
    std::cout << "规约维度: " << shapeToString(tc.reduceDims) << std::endl;
    std::cout << "保持维度: " << (tc.keepDim ? "是" : "否") << std::endl;
    
    std::vector<int64_t> outputShape = calcOutputShape(tc.inputShape, tc.reduceDims, tc.keepDim);
    std::vector<int64_t> inputStrides = calcStrides(tc.inputShape);
    std::vector<int64_t> outputStrides = calcStrides(outputShape);
    
    int64_t inputSize = calcTotalSize(tc.inputShape);
    int64_t outputSize = calcTotalSize(outputShape);
    
    std::cout << "计算输出形状: " << shapeToString(outputShape) << std::endl;
    std::cout << "期望输出形状: " << shapeToString(tc.expectedOutputShape) << std::endl;
    std::cout << "输入元素数: " << inputSize << std::endl;
    std::cout << "输出元素数: " << outputSize << std::endl;
    
    // 验证输出形状
    if (outputShape != tc.expectedOutputShape) {
        std::cout << "[错误] 输出形状不匹配!" << std::endl;
        return false;
    }
    
    // 准备输入数据
    std::vector<int8_t> inputData(inputSize, 1);
    inputData[0] = 0;  // 第一个元素设为 false
    std::vector<int8_t> outputData(outputSize, 0);
    
    // 分配设备内存
    void* inputDevAddr = nullptr;
    void* outputDevAddr = nullptr;
    aclrtMalloc(&inputDevAddr, inputSize * sizeof(int8_t), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&outputDevAddr, outputSize * sizeof(int8_t), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemcpy(inputDevAddr, inputSize, inputData.data(), inputSize, ACL_MEMCPY_HOST_TO_DEVICE);
    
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
    
    // 执行 ReduceAll
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    void* workspaceAddr = nullptr;
    
    auto ret = aclnnReduceAllGetWorkspaceSize(inputTensor, dims, tc.keepDim, outputTensor, &workspaceSize, &executor);
    if (ret != 0) {
        std::cout << "[错误] aclnnReduceAllGetWorkspaceSize 失败, 错误码: " << ret << std::endl;
        aclDestroyTensor(inputTensor);
        aclDestroyTensor(outputTensor);
        aclDestroyIntArray(dims);
        aclrtFree(inputDevAddr);
        aclrtFree(outputDevAddr);
        return false;
    }
    
    std::cout << "Workspace 大小: " << workspaceSize << " bytes" << std::endl;
    
    if (workspaceSize > 0) {
        aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    }
    
    ret = aclnnReduceAll(workspaceAddr, workspaceSize, executor, stream);
    if (ret != 0) {
        std::cout << "[错误] aclnnReduceAll 失败, 错误码: " << ret << std::endl;
        aclDestroyTensor(inputTensor);
        aclDestroyTensor(outputTensor);
        aclDestroyIntArray(dims);
        if (workspaceAddr) aclrtFree(workspaceAddr);
        aclrtFree(inputDevAddr);
        aclrtFree(outputDevAddr);
        return false;
    }
    
    aclrtSynchronizeStream(stream);
    
    // 拷回结果
    aclrtMemcpy(outputData.data(), outputSize, outputDevAddr, outputSize, ACL_MEMCPY_DEVICE_TO_HOST);
    
    // 打印结果（只打印前10个和后10个，避免输出过长）
    std::cout << "结果: [";
    if (outputSize <= 20) {
        for (int64_t i = 0; i < outputSize; i++) {
            std::cout << (int)outputData[i];
            if (i < outputSize - 1) std::cout << ", ";
        }
    } else {
        for (int64_t i = 0; i < 10; i++) {
            std::cout << (int)outputData[i] << ", ";
        }
        std::cout << "... ";
        for (int64_t i = outputSize - 10; i < outputSize; i++) {
            std::cout << (int)outputData[i];
            if (i < outputSize - 1) std::cout << ", ";
        }
    }
    std::cout << "]" << std::endl;
    
    // 验证结果：第一个应该是0（因为inputData[0]=0），其他应该是1
    bool passed = (outputData[0] == 0);
    for (int64_t i = 1; i < outputSize && passed; i++) {
        if (outputData[i] != 1) {
            passed = false;
            std::cout << "[错误] 位置 " << i << " 期望1，实际" << (int)outputData[i] << std::endl;
        }
    }
    
    std::cout << "[" << (passed ? "通过" : "失败") << "]" << std::endl;
    
    // 清理资源
    aclDestroyTensor(inputTensor);
    aclDestroyTensor(outputTensor);
    aclDestroyIntArray(dims);
    if (workspaceAddr) aclrtFree(workspaceAddr);
    aclrtFree(inputDevAddr);
    aclrtFree(outputDevAddr);
    
    return passed;
}

int main()
{
    // 初始化
    aclInit(nullptr);
    aclrtSetDevice(0);
    aclrtStream stream = nullptr;
    aclrtCreateStream(&stream);
    
    int passCount = 0;
    int failCount = 0;
    
    if (RUN_TEST_INDEX >= 0 && RUN_TEST_INDEX < static_cast<int>(testCases.size())) {
        // 运行单个测试
        if (runTestCase(testCases[RUN_TEST_INDEX], stream)) {
            passCount++;
        } else {
            failCount++;
        }
    } else {
        // 运行所有测试
        for (size_t i = 0; i < testCases.size(); i++) {
            std::cout << "\n[" << i << "/" << testCases.size() << "]";
            if (runTestCase(testCases[i], stream)) {
                passCount++;
            } else {
                failCount++;
            }
        }
    }
    
    // 打印统计
    std::cout << "\n========== 测试统计 ==========" << std::endl;
    std::cout << "通过: " << passCount << std::endl;
    std::cout << "失败: " << failCount << std::endl;
    std::cout << "总计: " << (passCount + failCount) << std::endl;
    std::cout << "==============================" << std::endl;
    
    // 清理
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
    
    return failCount > 0 ? 1 : 0;
}