/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <vector>
#include <cmath>
#include "acl/acl.h"
#include "aclnn_hard_swish_v2.h"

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
T HardSwishFunc(T x)
{
    float val = static_cast<float>(x);
    float result = val * std::min(std::max(val + 3.0f, 0.0f), 6.0f) / 6.0f;
    return static_cast<T>(result);
}

// 性能测试 - 大规模数据
int TestHardSwishV2Perf(int32_t deviceId, aclrtStream stream)
{
    LOG_PRINT("\n========== HardSwishV2 Performance Test ==========\n");
    
    // 使用大规模数据: 1M elements (1024 * 1024)
    std::vector<int64_t> inputShape = {1024, 1024};
    std::vector<int64_t> outShape = {1024, 1024};
    int64_t totalElements = GetShapeSize(inputShape);
    
    LOG_PRINT("Test shape: [1024, 1024] = %ld elements\n", totalElements);
    LOG_PRINT("Data size: %.2f MB\n", totalElements * sizeof(float) / 1024.0 / 1024.0);

    // 准备测试数据
    std::vector<float> inputHostData(totalElements);
    std::vector<float> outHostData(totalElements, 0.0f);
    
    // 填充测试数据: 随机值在[-6, 6]范围内
    for (int64_t i = 0; i < totalElements; i++) {
        inputHostData[i] = -6.0f + (i % 1200) * 0.01f;  // 生成[-6, 6]范围内的值
    }

    void* inputDeviceAddr = nullptr;
    void* outDeviceAddr = nullptr;
    aclTensor* inputTensor = nullptr;
    aclTensor* outTensor = nullptr;

    auto ret = CreateAclTensor(inputHostData, inputShape, &inputDeviceAddr, aclDataType::ACL_FLOAT, &inputTensor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("CreateAclTensor for input failed. ERROR: %d\n", ret); return ret);

    ret = CreateAclTensor(outHostData, outShape, &outDeviceAddr, aclDataType::ACL_FLOAT, &outTensor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("CreateAclTensor for output failed. ERROR: %d\n", ret); return ret);

    LOG_PRINT("Created tensors successfully.\n");

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    ret = aclnnHardSwishV2GetWorkspaceSize(inputTensor, outTensor, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnHardSwishV2GetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for workspace failed. ERROR: %d\n", ret); return ret);
    }

    // 执行多次以获得稳定的性能数据
    int iterations = 10;
    LOG_PRINT("\nRunning %d iterations for performance measurement...\n", iterations);
    
    for (int i = 0; i < iterations; i++) {
        ret = aclnnHardSwishV2(workspaceAddr, workspaceSize, executor, stream);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnHardSwishV2 failed. ERROR: %d\n", ret); return ret);
    }
    
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    LOG_PRINT("Performance test completed.\n");

    // 验证部分结果
    auto size = GetShapeSize(outShape);
    std::vector<float> resultData(size, 0.0f);
    ret = aclrtMemcpy(
        resultData.data(), resultData.size() * sizeof(float), outDeviceAddr, size * sizeof(float),
        ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    // 验证前10个元素
    LOG_PRINT("\nSample verification (first 10 elements):\n");
    LOG_PRINT("Index\tInput\t\tExpected\tActual\t\tError\n");
    LOG_PRINT("====================================================\n");

    bool allPassed = true;
    for (int64_t i = 0; i < std::min(size, (int64_t)10); i++) {
        float inputVal = inputHostData[i];
        float expected = HardSwishFunc(inputVal);
        float actual = resultData[i];
        float error = std::abs(expected - actual);

        LOG_PRINT("%ld\t%.4f\t\t%.4f\t\t%.4f\t\t%.6f\n",
                  i, inputVal, expected, actual, error);

        if (error > 1e-4) {
            allPassed = false;
        }
    }

    if (allPassed) {
        LOG_PRINT("\n[SUCCESS] Performance test passed!\n");
        LOG_PRINT("Processed %ld elements (%.2f MB) successfully.\n", 
                  totalElements, totalElements * sizeof(float) / 1024.0 / 1024.0);
    } else {
        LOG_PRINT("\n[FAILED] Some test cases failed!\n");
    }

    // 释放资源
    aclDestroyTensor(inputTensor);
    aclDestroyTensor(outTensor);
    aclrtFree(inputDeviceAddr);
    aclrtFree(outDeviceAddr);
    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }

    return allPassed ? 0 : 1;
}

int main()
{
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init failed. ERROR: %d\n", ret); return ret);

    int perfResult = TestHardSwishV2Perf(deviceId, stream);
    
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    return perfResult;
}
