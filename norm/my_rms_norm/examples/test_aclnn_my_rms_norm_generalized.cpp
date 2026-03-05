/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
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

struct TestCase {
    std::string name;
    std::vector<int64_t> shape;
    aclDataType dtype;
    double epsilon;
    double threshold;
};

int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t shapeSize = 1;
    for (auto i : shape) {
        shapeSize *= i;
    }
    return shapeSize;
}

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

template <typename T>
void MyRmsNormGolden(
    const std::vector<T>& x, const std::vector<T>& weight, std::vector<T>& y, int64_t batchSize, int64_t hiddenSize,
    double epsilon)
{
    for (int64_t b = 0; b < batchSize; b++) {
        double variance = 0.0;
        for (int64_t h = 0; h < hiddenSize; h++) {
            double val = static_cast<double>(x[b * hiddenSize + h]);
            variance += val * val;
        }
        variance /= hiddenSize;

        double invRms = 1.0 / std::sqrt(variance + epsilon);

        for (int64_t h = 0; h < hiddenSize; h++) {
            int64_t idx = b * hiddenSize + h;
            y[idx] = static_cast<T>(static_cast<double>(x[idx]) * invRms * static_cast<double>(weight[h]));
        }
    }
}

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

    for (size_t i = 0; i < totalElements; i++) {
        xHostData[i] = static_cast<T>((i % 100) - 50) / 100.0f;
    }
    for (int64_t i = 0; i < hiddenSize; i++) {
        weightHostData[i] = static_cast<T>((i % 10) + 1) / 10.0f;
    }

    std::vector<T> goldenData(totalElements);
    MyRmsNormGolden(xHostData, weightHostData, goldenData, batchSize, hiddenSize, testCase.epsilon);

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

    double maxDiff = 0.0;
    for (size_t i = 0; i < totalElements; i++) {
        double diff = std::abs(static_cast<double>(resultData[i]) - static_cast<double>(goldenData[i]));
        maxDiff = std::max(maxDiff, diff);
    }

    bool passed = (maxDiff < testCase.threshold);
    if (passed) {
        passCount++;
    } else {
        failCount++;
    }

    results.push_back({testCase.name, maxDiff});

    std::cout << "  " << testCase.name << std::endl;
    std::cout << "    Shape: " << ShapeToString(xShape) << ", Dtype: " 
              << (testCase.dtype == ACL_FLOAT ? "FP32" : "FP16")
              << ", Epsilon: " << testCase.epsilon << std::endl;
    std::cout << "    Max Diff: " << std::scientific << std::setprecision(6) << maxDiff 
              << ", Threshold: " << testCase.threshold << std::endl;
    std::cout << "    Result: " << (passed ? "✅ PASS" : "❌ FAIL") << std::endl;
    std::cout << std::endl;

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

int main()
{
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    std::cout << "============================================================" << std::endl;
    std::cout << "MyRmsNorm Generalized Test Suite" << std::endl;
    std::cout << "============================================================" << std::endl;
    std::cout << std::endl;

    std::vector<TestCase> testCases = {
        // FP32 Tests
        {"FP32_1D_Small", {1024}, ACL_FLOAT, 1e-6, 1e-4},
        {"FP32_2D_Small", {2, 1024}, ACL_FLOAT, 1e-6, 1e-4},
        {"FP32_2D_Medium", {4, 2048}, ACL_FLOAT, 1e-6, 1e-4},
        {"FP32_2D_Large", {8, 4096}, ACL_FLOAT, 1e-6, 1e-4},
        {"FP32_3D_LLM", {2, 512, 1024}, ACL_FLOAT, 1e-6, 1e-4},
        {"FP32_3D_Transformer", {2, 256, 768}, ACL_FLOAT, 1e-6, 1e-4},
        {"FP32_2D_LargeB", {128, 1024}, ACL_FLOAT, 1e-6, 1e-4},
        {"FP32_2D_LargeH", {2, 8192}, ACL_FLOAT, 1e-6, 1e-4},
        {"FP32_Epsilon_1e5", {2, 1024}, ACL_FLOAT, 1e-5, 1e-4},
        {"FP32_Epsilon_1e8", {2, 1024}, ACL_FLOAT, 1e-8, 1e-4},

        // FP16 Tests
        {"FP16_1D_Small", {1024}, ACL_FLOAT16, 1e-6, 1e-2},
        {"FP16_2D_Small", {2, 1024}, ACL_FLOAT16, 1e-6, 1e-2},
        {"FP16_2D_Medium", {4, 2048}, ACL_FLOAT16, 1e-6, 1e-2},
        {"FP16_2D_Large", {8, 4096}, ACL_FLOAT16, 1e-6, 1e-2},
        {"FP16_3D_LLM", {2, 512, 1024}, ACL_FLOAT16, 1e-6, 1e-2},
        {"FP16_3D_Transformer", {2, 256, 768}, ACL_FLOAT16, 1e-6, 1e-2},
        {"FP16_2D_LargeB", {128, 1024}, ACL_FLOAT16, 1e-6, 1e-2},
        {"FP16_2D_LargeH", {2, 8192}, ACL_FLOAT16, 1e-6, 1e-2},
        {"FP16_Epsilon_1e5", {2, 1024}, ACL_FLOAT16, 1e-5, 1e-2},
        {"FP16_Epsilon_1e8", {2, 1024}, ACL_FLOAT16, 1e-8, 1e-2},
    };

    int passCount = 0;
    int failCount = 0;
    std::vector<std::pair<std::string, double>> results;

    std::cout << "Running " << testCases.size() << " test cases..." << std::endl;
    std::cout << std::endl;

    for (const auto& testCase : testCases) {
        if (testCase.dtype == ACL_FLOAT) {
            RunSingleTest<float>(testCase, stream, passCount, failCount, results);
        } else {
            RunSingleTest<aclFloat16>(testCase, stream, passCount, failCount, results);
        }
    }

    std::cout << "============================================================" << std::endl;
    std::cout << "Test Summary" << std::endl;
    std::cout << "============================================================" << std::endl;
    std::cout << "Total:  " << testCases.size() << std::endl;
    std::cout << "Passed: " << passCount << std::endl;
    std::cout << "Failed: " << failCount << std::endl;
    std::cout << "Pass Rate: " << std::fixed << std::setprecision(1) 
              << (100.0 * passCount / testCases.size()) << "%" << std::endl;
    std::cout << std::endl;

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

    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    if (failCount == 0) {
        std::cout << "✅ All tests PASSED!" << std::endl;
    } else {
        std::cout << "❌ Some tests FAILED!" << std::endl;
    }

    return (failCount == 0) ? 0 : 1;
}
