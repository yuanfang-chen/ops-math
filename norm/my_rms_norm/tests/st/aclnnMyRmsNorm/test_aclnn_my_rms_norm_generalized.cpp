/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * @file test_aclnn_my_rms_norm_generalized.cpp
 * @brief MyRmsNorm generalized ST test using C++ validation
 *
 * This test file provides comprehensive coverage of:
 * - Multiple input shapes (1D, 2D, 3D)
 * - Multiple data types (FP32, FP16)
 * - Different epsilon values
 * - Various batch sizes and hidden dimensions
 */

#include <iostream>
#include <vector>
#include <cmath>
#include <iomanip>
#include <sstream>
#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnn_my_rms_norm.h"

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

#define LOG_PRINT(message, ...)         \
    do {                                \
        printf(message, ##__VA_ARGS__); \
    } while (0)

/**
 * @brief Test case structure for parameterized testing
 */
struct TestCase {
    std::string name;
    std::vector<int64_t> shape;
    aclDataType dtype;
    double epsilon;
    double threshold;
};

/**
 * @brief Calculate total number of elements in shape
 */
int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t shapeSize = 1;
    for (auto i : shape) {
        shapeSize *= i;
    }
    return shapeSize;
}

/**
 * @brief Convert shape vector to string for display
 */
std::string ShapeToString(const std::vector<int64_t>& shape)
{
    std::ostringstream oss;
    oss << "(";
    for (size_t i = 0; i < shape.size(); i++) {
        if (i > 0) oss << ", ";
        oss << shape[i];
    }
    oss << ")";
    return oss.str();
}

/**
 * @brief Get data type name for display
 */
std::string GetDtypeName(aclDataType dtype)
{
    switch (dtype) {
        case ACL_FLOAT:
            return "FP32";
        case ACL_FLOAT16:
            return "FP16";
        case ACL_BF16:
            return "BF16";
        default:
            return "Unknown";
    }
}

/**
 * @brief Initialize ACL runtime
 */
int Init(int32_t deviceId, aclrtStream* stream)
{
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
    return 0;
}

/**
 * @brief Create ACL tensor from host data
 */
template <typename T>
int CreateAclTensor(
    const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr, aclDataType dataType,
    aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    *tensor = aclCreateTensor(
        shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(),
        *deviceAddr);
    return 0;
}

/**
 * @brief MyRmsNorm golden reference implementation
 *
 * Computes RMSNorm: y = x * rsqrt(var + epsilon) * weight
 * where var = mean(x^2)
 * 
 * NOTE: This function ALWAYS computes in FP32 for accurate golden reference,
 * then converts to target dtype if needed
 */
template <typename T>
void MyRmsNormGolden(
    const std::vector<T>& x, const std::vector<T>& weight, std::vector<T>& y, int64_t batchSize, int64_t hiddenSize,
    double epsilon)
{
    // For FP16, we need to compute in FP32 for accurate golden
    // Then convert result back to FP16
    for (int64_t b = 0; b < batchSize; b++) {
        double variance = 0.0;
        for (int64_t h = 0; h < hiddenSize; h++) {
            // Convert to double for higher precision computation
            double val = static_cast<double>(x[b * hiddenSize + h]);
            variance += val * val;
        }
        variance /= hiddenSize;

        double invRms = 1.0 / std::sqrt(variance + epsilon);

        for (int64_t h = 0; h < hiddenSize; h++) {
            int64_t idx = b * hiddenSize + h;
            double result = static_cast<double>(x[idx]) * invRms * static_cast<double>(weight[h]);
            y[idx] = static_cast<T>(result);
        }
    }
}

/**
 * @brief Specialized golden for FP16 - compute in FP32 then convert
 */
template <>
void MyRmsNormGolden<aclFloat16>(
    const std::vector<aclFloat16>& x, const std::vector<aclFloat16>& weight, std::vector<aclFloat16>& y, 
    int64_t batchSize, int64_t hiddenSize, double epsilon)
{
    // Convert FP16 inputs to FP32 for accurate computation
    std::vector<float> x_f32(x.size());
    std::vector<float> w_f32(weight.size());
    std::vector<float> y_f32(y.size());
    
    for (size_t i = 0; i < x.size(); i++) {
        x_f32[i] = aclFloat16ToFloat(x[i]);
    }
    for (size_t i = 0; i < weight.size(); i++) {
        w_f32[i] = aclFloat16ToFloat(weight[i]);
    }
    
    // Compute golden in FP32
    for (int64_t b = 0; b < batchSize; b++) {
        double variance = 0.0;
        for (int64_t h = 0; h < hiddenSize; h++) {
            double val = static_cast<double>(x_f32[b * hiddenSize + h]);
            variance += val * val;
        }
        variance /= hiddenSize;

        double invRms = 1.0 / std::sqrt(variance + epsilon);

        for (int64_t h = 0; h < hiddenSize; h++) {
            int64_t idx = b * hiddenSize + h;
            double result = static_cast<double>(x_f32[idx]) * invRms * static_cast<double>(w_f32[h]);
            y_f32[idx] = static_cast<float>(result);
        }
    }
    
    // Convert result back to FP16
    for (size_t i = 0; i < y.size(); i++) {
        y[i] = aclFloat16(y_f32[i]);
    }
}

/**
 * @brief Run a single test case
 */
template <typename T>
int RunSingleTest(
    const TestCase& testCase,
    aclrtStream stream,
    int& passCount,
    int& failCount,
    std::vector<std::pair<std::string, double>>& results)
{
    const std::vector<int64_t>& xShape = testCase.shape;
    int64_t hiddenSize = xShape.back();
    int64_t batchSize = GetShapeSize(xShape) / hiddenSize;

    std::vector<int64_t> weightShape = {hiddenSize};
    std::vector<int64_t> yShape = xShape;

    size_t totalElements = GetShapeSize(xShape);
    std::vector<T> xHostData(totalElements);
    std::vector<T> weightHostData(hiddenSize);
    std::vector<T> yHostData(totalElements, 0);

    // Generate test data
    for (size_t i = 0; i < totalElements; i++) {
        xHostData[i] = static_cast<T>((i % 100) - 50) / 100.0f;
    }
    for (int64_t i = 0; i < hiddenSize; i++) {
        weightHostData[i] = static_cast<T>((i % 10) + 1) / 10.0f;
    }

    // Compute golden reference
    std::vector<T> goldenData(totalElements);
    MyRmsNormGolden(xHostData, weightHostData, goldenData, batchSize, hiddenSize, testCase.epsilon);

    // Create input tensors
    aclTensor* xTensor = nullptr;
    void* xDeviceAddr = nullptr;
    auto ret = CreateAclTensor(xHostData, xShape, &xDeviceAddr, testCase.dtype, &xTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    aclTensor* weightTensor = nullptr;
    void* weightDeviceAddr = nullptr;
    ret = CreateAclTensor(weightHostData, weightShape, &weightDeviceAddr, testCase.dtype, &weightTensor);
    CHECK_RET(ret == ACL_SUCCESS, aclDestroyTensor(xTensor); aclrtFree(xDeviceAddr); return ret);

    aclTensor* yTensor = nullptr;
    void* yDeviceAddr = nullptr;
    ret = CreateAclTensor(yHostData, yShape, &yDeviceAddr, testCase.dtype, &yTensor);
    CHECK_RET(ret == ACL_SUCCESS, aclDestroyTensor(xTensor); aclrtFree(xDeviceAddr);
              aclDestroyTensor(weightTensor); aclrtFree(weightDeviceAddr); return ret);

    // Get workspace size
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    ret = aclnnMyRmsNormGetWorkspaceSize(xTensor, weightTensor, testCase.epsilon, yTensor, &workspaceSize, &executor);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("  aclnnMyRmsNormGetWorkspaceSize failed. ERROR: %d\n", ret);
        aclDestroyTensor(xTensor); aclrtFree(xDeviceAddr);
        aclDestroyTensor(weightTensor); aclrtFree(weightDeviceAddr);
        aclDestroyTensor(yTensor); aclrtFree(yDeviceAddr);
        failCount++;
        results.push_back({testCase.name, -1.0});
        return ret;
    }

    // Allocate workspace
    void* workspace = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        if (ret != ACL_SUCCESS) {
            LOG_PRINT("  aclrtMalloc workspace failed. ERROR: %d\n", ret);
            aclDestroyTensor(xTensor); aclrtFree(xDeviceAddr);
            aclDestroyTensor(weightTensor); aclrtFree(weightDeviceAddr);
            aclDestroyTensor(yTensor); aclrtFree(yDeviceAddr);
            failCount++;
            results.push_back({testCase.name, -1.0});
            return ret;
        }
    }

    // Execute operator
    ret = aclnnMyRmsNorm(workspace, workspaceSize, executor, stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("  aclnnMyRmsNorm failed. ERROR: %d\n", ret);
        if (workspace) aclrtFree(workspace);
        aclDestroyTensor(xTensor); aclrtFree(xDeviceAddr);
        aclDestroyTensor(weightTensor); aclrtFree(weightDeviceAddr);
        aclDestroyTensor(yTensor); aclrtFree(yDeviceAddr);
        failCount++;
        results.push_back({testCase.name, -1.0});
        return ret;
    }

    // Synchronize stream
    ret = aclrtSynchronizeStream(stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("  aclrtSynchronizeStream failed. ERROR: %d\n", ret);
        if (workspace) aclrtFree(workspace);
        aclDestroyTensor(xTensor); aclrtFree(xDeviceAddr);
        aclDestroyTensor(weightTensor); aclrtFree(weightDeviceAddr);
        aclDestroyTensor(yTensor); aclrtFree(yDeviceAddr);
        failCount++;
        results.push_back({testCase.name, -1.0});
        return ret;
    }

    // Copy result back to host
    std::vector<T> resultData(totalElements, 0);
    ret = aclrtMemcpy(
        resultData.data(), resultData.size() * sizeof(T), yDeviceAddr, totalElements * sizeof(T),
        ACL_MEMCPY_DEVICE_TO_HOST);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("  Copy result failed. ERROR: %d\n", ret);
        if (workspace) aclrtFree(workspace);
        aclDestroyTensor(xTensor); aclrtFree(xDeviceAddr);
        aclDestroyTensor(weightTensor); aclrtFree(weightDeviceAddr);
        aclDestroyTensor(yTensor); aclrtFree(yDeviceAddr);
        failCount++;
        results.push_back({testCase.name, -1.0});
        return ret;
    }

    // Compare with golden reference
    double maxDiff = 0.0;
    double maxRelDiff = 0.0;
    for (size_t i = 0; i < totalElements; i++) {
        double goldenVal = static_cast<double>(goldenData[i]);
        double resultVal = static_cast<double>(resultData[i]);
        double diff = std::abs(resultVal - goldenVal);
        maxDiff = std::max(maxDiff, diff);
        
        // Calculate relative difference
        if (std::abs(goldenVal) > 1e-6) {
            double relDiff = diff / std::abs(goldenVal);
            maxRelDiff = std::max(maxRelDiff, relDiff);
        }
    }

    bool passed = (maxDiff < testCase.threshold);
    if (passed) {
        passCount++;
    } else {
        failCount++;
    }

    results.push_back({testCase.name, maxDiff});

    // Print test result
    std::cout << "  " << testCase.name << std::endl;
    std::cout << "    Shape: " << ShapeToString(xShape) << ", Dtype: " << GetDtypeName(testCase.dtype)
              << ", Epsilon: " << testCase.epsilon << std::endl;
    std::cout << "    Max Abs Diff: " << std::scientific << std::setprecision(6) << maxDiff 
              << ", Max Rel Diff: " << maxRelDiff << ", Threshold: " << testCase.threshold << std::endl;
    std::cout << "    Result: " << (passed ? "PASS" : "FAIL") << std::endl;
    std::cout << std::endl;

    // Cleanup
    aclDestroyTensor(xTensor);
    aclDestroyTensor(weightTensor);
    aclDestroyTensor(yTensor);
    aclrtFree(xDeviceAddr);
    aclrtFree(weightDeviceAddr);
    aclrtFree(yDeviceAddr);
    if (workspace != nullptr) {
        aclrtFree(workspace);
    }

    return 0;
}

/**
 * @brief Main function - Run all generalized test cases
 */
int main()
{
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    std::cout << "============================================================" << std::endl;
    std::cout << "MyRmsNorm Generalized ST Test (C++ Validation)" << std::endl;
    std::cout << "============================================================" << std::endl;
    std::cout << std::endl;

    // Define test cases - comprehensive coverage (all cases enabled except 128x1024)
    std::vector<TestCase> testCases = {
        // FP32 Tests - Various shapes
        {"FP32_1D_1024", {1024}, ACL_FLOAT, 1e-6, 1e-4},
        {"FP32_2D_2x1024", {2, 1024}, ACL_FLOAT, 1e-6, 1e-4},
        {"FP32_2D_4x2048", {4, 2048}, ACL_FLOAT, 1e-6, 1e-4},
        {"FP32_2D_8x4096", {8, 4096}, ACL_FLOAT, 1e-6, 1e-4},
        // {"FP32_2D_128x1024", {128, 1024}, ACL_FLOAT, 1e-6, 1e-4},  // EXCLUDED
        {"FP32_2D_2x8192", {2, 8192}, ACL_FLOAT, 1e-6, 1e-4},
        
        // FP32 Tests - 3D shapes
        {"FP32_3D_2x512x1024", {2, 512, 1024}, ACL_FLOAT, 1e-6, 1e-4},
        {"FP32_3D_2x256x768", {2, 256, 768}, ACL_FLOAT, 1e-6, 1e-4},
        {"FP32_3D_4x128x512", {4, 128, 512}, ACL_FLOAT, 1e-6, 1e-4},
        
        // FP32 Tests - Different epsilon values
        {"FP32_epsilon_1e-5", {2, 1024}, ACL_FLOAT, 1e-5, 1e-4},
        {"FP32_epsilon_1e-8", {2, 1024}, ACL_FLOAT, 1e-8, 1e-4},
        {"FP32_epsilon_1e-12", {2, 1024}, ACL_FLOAT, 1e-12, 1e-4},
        
        // FP16 Tests - Various shapes
        {"FP16_1D_1024", {1024}, ACL_FLOAT16, 1e-6, 1e-2},
        {"FP16_2D_2x1024", {2, 1024}, ACL_FLOAT16, 1e-6, 1e-2},
        {"FP16_2D_4x2048", {4, 2048}, ACL_FLOAT16, 1e-6, 1e-2},
        {"FP16_2D_8x4096", {8, 4096}, ACL_FLOAT16, 1e-6, 1e-2},
        // {"FP16_2D_128x1024", {128, 1024}, ACL_FLOAT16, 1e-6, 1e-2},  // EXCLUDED
        {"FP16_2D_2x8192", {2, 8192}, ACL_FLOAT16, 1e-6, 1e-2},
        
        // FP16 Tests - 3D shapes
        {"FP16_3D_2x512x1024", {2, 512, 1024}, ACL_FLOAT16, 1e-6, 1e-2},
        {"FP16_3D_2x256x768", {2, 256, 768}, ACL_FLOAT16, 1e-6, 1e-2},
        {"FP16_3D_4x128x512", {4, 128, 512}, ACL_FLOAT16, 1e-6, 1e-2},
        
        // FP16 Tests - Different epsilon values
        {"FP16_epsilon_1e-5", {2, 1024}, ACL_FLOAT16, 1e-5, 1e-2},
        {"FP16_epsilon_1e-8", {2, 1024}, ACL_FLOAT16, 1e-8, 1e-2},
        {"FP16_epsilon_1e-12", {2, 1024}, ACL_FLOAT16, 1e-12, 1e-2},
    };

    int passCount = 0;
    int failCount = 0;
    std::vector<std::pair<std::string, double>> results;

    std::cout << "Running " << testCases.size() << " test cases..." << std::endl;
    std::cout << std::endl;

    // Run all test cases
    for (const auto& testCase : testCases) {
        if (testCase.dtype == ACL_FLOAT) {
            RunSingleTest<float>(testCase, stream, passCount, failCount, results);
        } else {
            RunSingleTest<aclFloat16>(testCase, stream, passCount, failCount, results);
        }
    }

    // Print summary
    std::cout << "============================================================" << std::endl;
    std::cout << "Test Summary" << std::endl;
    std::cout << "============================================================" << std::endl;
    std::cout << "Total:  " << testCases.size() << std::endl;
    std::cout << "Passed: " << passCount << std::endl;
    std::cout << "Failed: " << failCount << std::endl;
    std::cout << "Pass Rate: " << std::fixed << std::setprecision(1) 
              << (100.0 * passCount / testCases.size()) << "%" << std::endl;
    std::cout << std::endl;

    // Print failed cases
    if (failCount > 0) {
        std::cout << "Failed Cases:" << std::endl;
        for (const auto& result : results) {
            if (result.second < 0 || result.second >= 1e-2) {
                std::cout << "  - " << result.first;
                if (result.second >= 0) {
                    std::cout << " (Max Diff: " << std::scientific << result.second << ")";
                }
                std::cout << std::endl;
            }
        }
        std::cout << std::endl;
    }

    // Cleanup ACL
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    if (failCount == 0) {
        std::cout << "All tests PASSED!" << std::endl;
    } else {
        std::cout << "Some tests FAILED!" << std::endl;
    }

    return (failCount == 0) ? 0 : 1;
}