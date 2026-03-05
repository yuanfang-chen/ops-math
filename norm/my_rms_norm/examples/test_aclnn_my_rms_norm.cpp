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

int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t shapeSize = 1;
    for (auto i : shape) {
        shapeSize *= i;
    }
    return shapeSize;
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

int main()
{
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    const int64_t batchSize = 2;
    const int64_t hiddenSize = 1024;
    const double epsilon = 1e-6;

    std::vector<int64_t> xShape = {batchSize, hiddenSize};
    std::vector<int64_t> weightShape = {hiddenSize};
    std::vector<int64_t> yShape = {batchSize, hiddenSize};

    std::vector<float> xHostData(batchSize * hiddenSize);
    std::vector<float> weightHostData(hiddenSize);
    std::vector<float> yHostData(batchSize * hiddenSize, 0);

    for (int64_t i = 0; i < batchSize * hiddenSize; i++) {
        xHostData[i] = static_cast<float>((i % 100) - 50) / 100.0f;
    }
    for (int64_t i = 0; i < hiddenSize; i++) {
        weightHostData[i] = static_cast<float>((i % 10) + 1) / 10.0f;
    }

    std::vector<float> goldenData(batchSize * hiddenSize);
    MyRmsNormGolden(xHostData, weightHostData, goldenData, batchSize, hiddenSize, epsilon);

    aclTensor* xTensor = nullptr;
    void* xDeviceAddr = nullptr;
    ret = CreateAclTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT, &xTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    aclTensor* weightTensor = nullptr;
    void* weightDeviceAddr = nullptr;
    ret = CreateAclTensor(weightHostData, weightShape, &weightDeviceAddr, aclDataType::ACL_FLOAT, &weightTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    aclTensor* yTensor = nullptr;
    void* yDeviceAddr = nullptr;
    ret = CreateAclTensor(yHostData, yShape, &yDeviceAddr, aclDataType::ACL_FLOAT, &yTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    std::cout << "MyRmsNorm test setup complete" << std::endl;
    std::cout << "Batch size: " << batchSize << std::endl;
    std::cout << "Hidden size: " << hiddenSize << std::endl;
    std::cout << "Epsilon: " << epsilon << std::endl;

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    ret = aclnnMyRmsNormGetWorkspaceSize(xTensor, weightTensor, epsilon, yTensor, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnMyRmsNormGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

    std::cout << "Workspace size: " << workspaceSize << std::endl;

    void* workspace = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc workspace failed. ERROR: %d\n", ret); return ret);
    }

    ret = aclnnMyRmsNorm(workspace, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnMyRmsNorm failed. ERROR: %d\n", ret); return ret);

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    std::cout << "MyRmsNorm executed successfully!" << std::endl;

    auto size = GetShapeSize(yShape);
    std::vector<float> resultData(size, 0);
    ret = aclrtMemcpy(
        resultData.data(), resultData.size() * sizeof(resultData[0]), yDeviceAddr, size * sizeof(resultData[0]),
        ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);

    std::cout << "\nResult verification (first 10 elements):" << std::endl;
    std::cout << "Index\tNPU Result\tGolden\t\tDifference" << std::endl;
    double maxDiff = 0.0;
    int64_t displayCount = (size < 10) ? size : 10;
    for (int64_t i = 0; i < displayCount; i++) {
        double diff = std::abs(resultData[i] - goldenData[i]);
        maxDiff = std::max(maxDiff, diff);
        printf("%ld\t%.6f\t%.6f\t%.6f\n", i, resultData[i], goldenData[i], diff);
    }

    for (int64_t i = 10; i < size; i++) {
        double diff = std::abs(resultData[i] - goldenData[i]);
        maxDiff = std::max(maxDiff, diff);
    }

    std::cout << "\nMax absolute difference: " << maxDiff << std::endl;
    if (maxDiff < 1e-4) {
        std::cout << "✓ Test PASSED (precision within threshold)" << std::endl;
    } else {
        std::cout << "✗ Test FAILED (precision exceeds threshold)" << std::endl;
    }

    aclDestroyTensor(xTensor);
    aclDestroyTensor(weightTensor);
    aclDestroyTensor(yTensor);

    aclrtFree(xDeviceAddr);
    aclrtFree(weightDeviceAddr);
    aclrtFree(yDeviceAddr);
    if (workspace != nullptr) {
        aclrtFree(workspace);
    }

    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    std::cout << "Test completed!" << std::endl;
    return 0;
}
