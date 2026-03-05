/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * MyRmsNorm Quick Test with proper FP16 handling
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

// FP32 specialization
int CreateAclTensor(
    const std::vector<float>& hostData, const std::vector<int64_t>& shape, void** deviceAddr, aclDataType dataType,
    aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(float);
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

// FP16 specialization
int CreateAclTensor(
    const std::vector<aclFloat16>& hostData, const std::vector<int64_t>& shape, void** deviceAddr, aclDataType dataType,
    aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(aclFloat16);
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

// FP32 golden computation
void MyRmsNormGoldenFP32(
    const std::vector<float>& x, const std::vector<float>& weight, std::vector<float>& y, int64_t batchSize, int64_t hiddenSize,
    double epsilon)
{
    for (int64_t b = 0; b < batchSize; b++) {
        double variance = 0.0;
        for (int64_t h = 0; h < hiddenSize; h++) {
            double val = static_cast<double>(x[b * hiddenSize + h]);
            variance += val * val;
        }
        variance /= hiddenSize;
        double rms = std::sqrt(variance + epsilon);
        
        for (int64_t h = 0; h < hiddenSize; h++) {
            double val = static_cast<double>(x[b * hiddenSize + h]);
            double w = static_cast<double>(weight[h]);
            y[b * hiddenSize + h] = static_cast<float>((val / rms) * w);
        }
    }
}

// FP16 golden computation
void MyRmsNormGoldenFP16(
    const std::vector<aclFloat16>& x, const std::vector<aclFloat16>& weight, std::vector<aclFloat16>& y, int64_t batchSize, int64_t hiddenSize,
    double epsilon)
{
    for (int64_t b = 0; b < batchSize; b++) {
        double variance = 0.0;
        for (int64_t h = 0; h < hiddenSize; h++) {
            double val = aclFloat16ToFloat(x[b * hiddenSize + h]);
            variance += val * val;
        }
        variance /= hiddenSize;
        double rms = std::sqrt(variance + epsilon);
        
        for (int64_t h = 0; h < hiddenSize; h++) {
            double val = aclFloat16ToFloat(x[b * hiddenSize + h]);
            double w = aclFloat16ToFloat(weight[h]);
            y[b * hiddenSize + h] = aclFloatToFloat16(static_cast<float>((val / rms) * w));
        }
    }
}

int RunSingleTestFP32(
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
    std::vector<float> xHostData(totalElements);
    std::vector<float> weightHostData(hiddenSize);
    std::vector<float> yHostData(totalElements, 0);

    for (size_t i = 0; i < totalElements; i++) {
        xHostData[i] = static_cast<float>((i % 100) - 50) / 100.0f;
    }
    for (int64_t i = 0; i < hiddenSize; i++) {
        weightHostData[i] = static_cast<float>((i % 10) + 1) / 10.0f;
    }

    std::vector<float> goldenData(totalElements);
    MyRmsNormGoldenFP32(xHostData, weightHostData, goldenData, batchSize, hiddenSize, testCase.epsilon);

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

    std::vector<float> resultData(totalElements, 0);
    ret = aclrtMemcpy(
        resultData.data(), resultData.size() * sizeof(float), yDeviceAddr, totalElements * sizeof(float),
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
    std::cout << "    Shape: " << ShapeToString(xShape) << ", Dtype: FP32, Epsilon: " << testCase.epsilon << std::endl;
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

int RunSingleTestFP16(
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
    std::vector<aclFloat16> xHostData(totalElements);
    std::vector<aclFloat16> weightHostData(hiddenSize);
    std::vector<aclFloat16> yHostData(totalElements, 0);

    for (size_t i = 0; i < totalElements; i++) {
        float val = static_cast<float>((i % 100) - 50) / 100.0f;
        xHostData[i] = aclFloatToFloat16(val);
    }
    for (int64_t i = 0; i < hiddenSize; i++) {
        float val = static_cast<float>((i % 10) + 1) / 10.0f;
        weightHostData[i] = aclFloatToFloat16(val);
    }

    std::vector<aclFloat16> goldenData(totalElements);
    MyRmsNormGoldenFP16(xHostData, weightHostData, goldenData, batchSize, hiddenSize, testCase.epsilon);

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

    std::vector<aclFloat16> resultData(totalElements, 0);
    ret = aclrtMemcpy(
        resultData.data(), resultData.size() * sizeof(aclFloat16), yDeviceAddr, totalElements * sizeof(aclFloat16),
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
        double result = aclFloat16ToFloat(resultData[i]);
        double golden = aclFloat16ToFloat(goldenData[i]);
        double diff = std::abs(result - golden);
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
    std::cout << "    Shape: " << ShapeToString(xShape) << ", Dtype: FP16, Epsilon: " << testCase.epsilon << std::endl;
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
    std::cout << "MyRmsNorm Quick Test Suite (FP16/FP32)" << std::endl;
    std::cout << "============================================================" << std::endl;
    std::cout << std::endl;

    std::vector<TestCase> testCases = {
        // FP32 Tests
        {"FP32_1D_Small", {1024}, ACL_FLOAT, 1e-6, 1e-4},
        {"FP32_2D_Small", {2, 1024}, ACL_FLOAT, 1e-6, 1e-4},
        {"FP32_2D_Medium", {4, 2048}, ACL_FLOAT, 1e-6, 1e-4},
        {"FP32_Epsilon_1e5", {2, 1024}, ACL_FLOAT, 1e-5, 1e-4},
        {"FP32_Epsilon_1e8", {2, 1024}, ACL_FLOAT, 1e-8, 1e-4},
        
        // FP16 Tests
        {"FP16_1D_Small", {1024}, ACL_FLOAT16, 1e-6, 1e-2},
        {"FP16_2D_Small", {2, 1024}, ACL_FLOAT16, 1e-6, 1e-2},
        {"FP16_2D_Medium", {4, 2048}, ACL_FLOAT16, 1e-6, 1e-2},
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
            RunSingleTestFP32(testCase, stream, passCount, failCount, results);
        } else {
            RunSingleTestFP16(testCase, stream, passCount, failCount, results);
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
