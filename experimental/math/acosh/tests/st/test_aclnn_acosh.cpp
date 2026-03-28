/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * 我们正常的版权申明，下面是我们的备注
 *
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */ 
 
/**
 * @file test_aclnn_acosh.cpp
 * @brief Acosh 算子 ST 测试代码
 *
 * 功能：计算 Acosh (反双曲余弦) 函数
 * 公式：acosh(x) = ln(x + sqrt(x² - 1))
 * 定义域：x >= 1
 */

#include <iostream>
#include <vector>
#include <cmath>
#include <limits>

#include "acl/acl.h"
#include "aclnn_acosh.h"

#define LOG_PRINT(fmt, ...) printf(fmt "\n", ##__VA_ARGS__)

// ============================================================================
// 辅助函数
// ============================================================================

int64_t GetShapeSize(const std::vector<int64_t>& shape) {
    int64_t size = 1;
    for (auto dim : shape) size *= dim;
    return size;
}

// ============================================================================
// CPU Golden 计算函数
// ============================================================================

template<typename T>
void ComputeGolden(const T* x, T* output, size_t size) {
    for (size_t i = 0; i < size; ++i) {
        T val = x[i];
        if (val < static_cast<T>(1.0)) {
            // 定义域外，返回 NaN
            output[i] = std::numeric_limits<T>::quiet_NaN();
        } else {
            // acosh(x) = ln(x + sqrt(x² - 1))
            T x_squared = val * val;
            T sqrt_term = std::sqrt(x_squared - static_cast<T>(1.0));
            output[i] = std::log(val + sqrt_term);
        }
    }
}

// ============================================================================
// 精度比对函数
// ============================================================================

template<typename T>
bool CompareResults(const T* golden, const T* actual, size_t size, double rtol = 1e-5, double atol = 1e-8) {
    int mismatch = 0;
    for (size_t i = 0; i < size; ++i) {
        T g = golden[i];
        T a = actual[i];
        
        // 处理 NaN
        if (std::isnan(g) && std::isnan(a)) {
            continue;
        }
        
        double diff = std::abs(static_cast<double>(g) - static_cast<double>(a));
        double threshold = atol + rtol * std::abs(static_cast<double>(g));
        
        if (diff > threshold) {
            if (mismatch < 10) {
                LOG_PRINT("Mismatch at index %zu: golden=%.6f, actual=%.6f, diff=%.6e",
                         i, static_cast<double>(g), static_cast<double>(a), diff);
            }
            mismatch++;
        }
    }
    
    if (mismatch > 0) {
        LOG_PRINT("Total mismatches: %d / %zu", mismatch, size);
        return false;
    }
    return true;
}

// ============================================================================
// 测试用例
// ============================================================================

template<typename T>
bool TestAcosh(const std::vector<int64_t>& shape, const std::vector<T>& inputData) {
    LOG_PRINT("========================================");
    LOG_PRINT("Testing Acosh with shape [%ld]", shape[0]);
    
    int64_t size = GetShapeSize(shape);
    
    // 1. 初始化 ACL
    aclError ret = aclInit(nullptr);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclInit failed: %d", ret);
        return false;
    }
    
    // 2. 设置设备
    ret = aclrtSetDevice(0);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclrtSetDevice failed: %d", ret);
        aclFinalize();
        return false;
    }
    
    // 3. 创建 stream
    aclrtStream stream;
    ret = aclrtCreateStream(&stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclrtCreateStream failed: %d", ret);
        aclrtResetDevice(0);
        aclFinalize();
        return false;
    }
    
    // 4. 分配设备内存
    void* devInput = nullptr;
    void* devOutput = nullptr;
    size_t bytes = size * sizeof(T);
    
    ret = aclrtMalloc(&devInput, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclrtMalloc input failed: %d", ret);
        goto cleanup;
    }
    
    ret = aclrtMalloc(&devOutput, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclrtMalloc output failed: %d", ret);
        goto cleanup;
    }
    
    // 5. 拷贝输入数据到设备
    ret = aclrtMemcpy(devInput, bytes, inputData.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclrtMemcpy H2D failed: %d", ret);
        goto cleanup;
    }
    
    // 6. 创建 tensor
    aclDataType dtype = (sizeof(T) == 4) ? ACL_FLOAT : ACL_FLOAT16;
    aclTensor* inputTensor = aclCreateTensor(shape.data(), shape.size(), dtype, nullptr, 0, 
                                              ACL_FORMAT_ND, shape.data(), shape.size(), devInput);
    aclTensor* outputTensor = aclCreateTensor(shape.data(), shape.size(), dtype, nullptr, 0,
                                               ACL_FORMAT_ND, shape.data(), shape.size(), devOutput);
    
    // 7. 获取 workspace 大小
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    ret = aclnnAcoshGetWorkspaceSize(inputTensor, outputTensor, &workspaceSize, &executor);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclnnAcoshGetWorkspaceSize failed: %d", ret);
        goto cleanup;
    }
    
    // 8. 分配 workspace
    void* workspace = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        if (ret != ACL_SUCCESS) {
            LOG_PRINT("aclrtMalloc workspace failed: %d", ret);
            goto cleanup;
        }
    }
    
    // 9. 执行算子
    ret = aclnnAcosh(workspace, workspaceSize, executor, stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclnnAcosh failed: %d", ret);
        goto cleanup;
    }
    
    // 10. 同步 stream
    ret = aclrtSynchronizeStream(stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclrtSynchronizeStream failed: %d", ret);
        goto cleanup;
    }
    
    // 11. 拷贝输出数据到主机
    std::vector<T> outputData(size);
    ret = aclrtMemcpy(outputData.data(), bytes, devOutput, bytes, ACL_MEMCPY_DEVICE_TO_HOST);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclrtMemcpy D2H failed: %d", ret);
        goto cleanup;
    }
    
    // 12. 计算 golden 结果
    std::vector<T> goldenData(size);
    ComputeGolden(inputData.data(), goldenData.data(), size);
    
    // 13. 比对结果
    bool passed = CompareResults(goldenData.data(), outputData.data(), size);
    
    LOG_PRINT("Test %s", passed ? "PASSED" : "FAILED");
    
cleanup:
    if (workspace) aclrtFree(workspace);
    if (devInput) aclrtFree(devInput);
    if (devOutput) aclrtFree(devOutput);
    if (inputTensor) aclDestroyTensor(inputTensor);
    if (outputTensor) aclDestroyTensor(outputTensor);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
    
    return passed;
}

// ============================================================================
// 主函数
// ============================================================================

int main() {
    LOG_PRINT("========================================");
    LOG_PRINT("Acosh Operator Test");
    LOG_PRINT("========================================");
    
    bool allPassed = true;
    
    // 测试用例 1: 基本功能测试
    {
        std::vector<int64_t> shape = {8};
        std::vector<float> input = {1.0f, 1.5f, 2.0f, 3.0f, 5.0f, 10.0f, 50.0f, 100.0f};
        allPassed &= TestAcosh(shape, input);
    }
    
    // 测试用例 2: 边界值测试
    {
        std::vector<int64_t> shape = {4};
        std::vector<float> input = {1.0f, 1.001f, 1.1f, 1000.0f};
        allPassed &= TestAcosh(shape, input);
    }
    
    // 测试用例 3: 大数组测试
    {
        std::vector<int64_t> shape = {1024};
        std::vector<float> input(1024);
        for (int i = 0; i < 1024; i++) {
            input[i] = 1.0f + static_cast<float>(i) * 0.1f;
        }
        allPassed &= TestAcosh(shape, input);
    }
    
    LOG_PRINT("========================================");
    LOG_PRINT("All tests %s", allPassed ? "PASSED" : "FAILED");
    LOG_PRINT("========================================");
    
    return allPassed ? 0 : 1;
}
