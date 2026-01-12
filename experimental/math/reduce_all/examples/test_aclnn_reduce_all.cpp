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
#include <cstring>

#include "acl/acl.h"
#include "aclnnop/aclnn_reduce_all.h"

#define CHECK_RET(cond, return_expr) \
    do { \
        if (!(cond)) { \
            return_expr; \
        } \
    } while (0)

#define LOG_PRINT(message, ...) \
    do { \
        printf(message, ##__VA_ARGS__); \
    } while (0)

int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t size = 1;
    for (auto dim : shape) {
        size *= dim;
    }
    return size;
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
    const std::vector<T>& hostData,
    const std::vector<int64_t>& shape,
    void** deviceAddr,
    aclDataType dataType,
    aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);

    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);

    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    std::vector<int64_t> strides(shape.size());
    strides[shape.size() - 1] = 1;
    for (int i = shape.size() - 2; i >= 0; i--) {
        strides[i] = strides[i + 1] * shape[i + 1];
    }

    *tensor = aclCreateTensor(
        shape.data(), shape.size(), dataType, strides.data(), 0,
        aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), *deviceAddr);
    return 0;
}

int main()
{
    LOG_PRINT("========================================\n");
    LOG_PRINT("    ReduceAll Operator Test Start\n");
    LOG_PRINT("========================================\n\n");

    // 1. 初始化
    LOG_PRINT("[Step 1] Initializing ACL...\n");
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);
    LOG_PRINT("[Step 1] ACL initialized successfully. Device ID: %d\n\n", deviceId);

    // 2. 创建输入数据
    LOG_PRINT("[Step 2] Creating input data...\n");
    // 输入 x: shape [2, 3]，int8 类型表示布尔值 (1=True, 0=False)
    std::vector<int64_t> xShape = {2, 3};
    std::vector<int8_t> xData = {
        1, 1, 1,  // 第一行全为 True
        1, 0, 1   // 第二行有一个 False
    };

    // axes: 沿最后一维归约
    std::vector<int64_t> axesShape = {1};
    std::vector<int32_t> axesData = {-1};

    // 输出 y: shape [2] (keep_dims=false)
    std::vector<int64_t> yShape = {2};
    std::vector<int8_t> yData(GetShapeSize(yShape), 0);

    LOG_PRINT("  Input x shape: [%ld, %ld]\n", xShape[0], xShape[1]);
    LOG_PRINT("  Input x data (int8 as bool):\n");
    for (size_t i = 0; i < xShape[0]; i++) {
        LOG_PRINT("    Row %zu: ", i);
        for (size_t j = 0; j < xShape[1]; j++) {
            LOG_PRINT("%d ", static_cast<int>(xData[i * xShape[1] + j]));
        }
        LOG_PRINT("\n");
    }
    LOG_PRINT("  Axes: [%d] (reduce along last dimension)\n", axesData[0]);
    LOG_PRINT("  Output y shape: [%ld]\n", yShape[0]);
    LOG_PRINT("  keep_dims: false\n\n");

    // 3. 创建 aclTensor
    LOG_PRINT("[Step 3] Creating aclTensors and copying data to device...\n");
    void* xAddr = nullptr;
    void* axesAddr = nullptr;
    void* yAddr = nullptr;
    aclTensor* x = nullptr;
    aclTensor* axes = nullptr;
    aclTensor* y = nullptr;

    ret = CreateAclTensor(xData, xShape, &xAddr, aclDataType::ACL_INT8, &x);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("CreateAclTensor for x failed\n"); return ret);
    LOG_PRINT("  Created tensor x, device addr: %p\n", xAddr);

    ret = CreateAclTensor(axesData, axesShape, &axesAddr, aclDataType::ACL_INT32, &axes);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("CreateAclTensor for axes failed\n"); return ret);
    LOG_PRINT("  Created tensor axes, device addr: %p\n", axesAddr);

    ret = CreateAclTensor(yData, yShape, &yAddr, aclDataType::ACL_INT8, &y);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("CreateAclTensor for y failed\n"); return ret);
    LOG_PRINT("  Created tensor y, device addr: %p\n", yAddr);
    LOG_PRINT("[Step 3] All tensors created successfully.\n\n");

    // 4. 调用 aclnnReduceAll
    LOG_PRINT("[Step 4] Calling aclnnReduceAllGetWorkspaceSize...\n");
    bool keepDims = false;
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    ret = aclnnReduceAllGetWorkspaceSize(x, axes, keepDims, y, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnReduceAllGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
    LOG_PRINT("  Workspace size: %lu bytes\n", workspaceSize);
    LOG_PRINT("  Executor created: %p\n", executor);

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc workspace failed. ERROR: %d\n", ret); return ret);
        LOG_PRINT("  Workspace allocated: %p\n", workspaceAddr);
    } else {
        LOG_PRINT("  No workspace needed.\n");
    }
    LOG_PRINT("[Step 4] GetWorkspaceSize completed.\n\n");

    LOG_PRINT("[Step 5] Executing aclnnReduceAll...\n");
    ret = aclnnReduceAll(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnReduceAll failed. ERROR: %d\n", ret); return ret);
    LOG_PRINT("[Step 5] aclnnReduceAll submitted to stream.\n\n");

    // 5. 同步等待
    LOG_PRINT("[Step 6] Synchronizing stream...\n");
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);
    LOG_PRINT("[Step 6] Stream synchronized successfully.\n\n");

    // 6. 读取结果
    LOG_PRINT("[Step 7] Reading result from device...\n");
    std::vector<int8_t> resultData(GetShapeSize(yShape));
    ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(int8_t), yAddr,
                      resultData.size() * sizeof(int8_t), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy result failed. ERROR: %d\n", ret); return ret);
    LOG_PRINT("[Step 7] Result copied to host.\n\n");

    // 7. 打印结果
    LOG_PRINT("========================================\n");
    LOG_PRINT("           Test Results\n");
    LOG_PRINT("========================================\n\n");

    LOG_PRINT("Input x (shape [%ld, %ld]):\n", xShape[0], xShape[1]);
    for (size_t i = 0; i < xShape[0]; i++) {
        LOG_PRINT("  Row %zu: [", i);
        for (size_t j = 0; j < xShape[1]; j++) {
            LOG_PRINT("%d", static_cast<int>(xData[i * xShape[1] + j]));
            if (j < xShape[1] - 1) LOG_PRINT(", ");
        }
        LOG_PRINT("]\n");
    }

    LOG_PRINT("\nAxes: [%d] (last dimension)\n", axesData[0]);
    LOG_PRINT("Operation: ReduceAll (logical AND reduction)\n");
    LOG_PRINT("keep_dims: %s\n\n", keepDims ? "true" : "false");

    LOG_PRINT("Output y (shape [%ld]):\n", yShape[0]);
    LOG_PRINT("  Actual:   [");
    for (size_t i = 0; i < yShape[0]; i++) {
        LOG_PRINT("%d", static_cast<int>(resultData[i]));
        if (i < yShape[0] - 1) LOG_PRINT(", ");
    }
    LOG_PRINT("]\n");

    // 预期结果: [1, 0]
    // 第一行: 1 AND 1 AND 1 = 1 (True)
    // 第二行: 1 AND 0 AND 1 = 0 (False)
    std::vector<int8_t> expectedData = {1, 0};
    LOG_PRINT("  Expected: [");
    for (size_t i = 0; i < expectedData.size(); i++) {
        LOG_PRINT("%d", static_cast<int>(expectedData[i]));
        if (i < expectedData.size() - 1) LOG_PRINT(", ");
    }
    LOG_PRINT("]\n\n");

    // 验证结果
    bool passed = true;
    for (size_t i = 0; i < yShape[0]; i++) {
        if (resultData[i] != expectedData[i]) {
            passed = false;
            LOG_PRINT("  MISMATCH at index %zu: actual=%d, expected=%d\n",
                      i, static_cast<int>(resultData[i]), static_cast<int>(expectedData[i]));
        }
    }

    LOG_PRINT("Explanation:\n");
    LOG_PRINT("  Row 0: 1 AND 1 AND 1 = 1 (all True -> True)\n");
    LOG_PRINT("  Row 1: 1 AND 0 AND 1 = 0 (has False -> False)\n\n");

    // 8. 清理资源
    LOG_PRINT("[Step 8] Cleaning up resources...\n");
    aclDestroyTensor(x);
    aclDestroyTensor(axes);
    aclDestroyTensor(y);
    aclrtFree(xAddr);
    aclrtFree(axesAddr);
    aclrtFree(yAddr);
    if (workspaceAddr != nullptr) {
        aclrtFree(workspaceAddr);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    LOG_PRINT("[Step 8] Cleanup completed.\n\n");

    LOG_PRINT("========================================\n");
    if (passed) {
        LOG_PRINT("    TEST PASSED!\n");
    } else {
        LOG_PRINT("    TEST FAILED!\n");
    }
    LOG_PRINT("========================================\n");

    return passed ? 0 : 1;
}
