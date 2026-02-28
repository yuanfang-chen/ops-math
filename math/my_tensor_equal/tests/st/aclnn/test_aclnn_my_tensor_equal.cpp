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
#include <memory>
#include <cstring>
#include "acl/acl.h"
#include "aclnnop/aclnn_my_tensor_equal.h"

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

#define LOG_PRINT(message, ...)     \
    do {                            \
        printf(message, ##__VA_ARGS__); \
    } while (0)

int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t shapeSize = 1;
    for (auto dim : shape) {
        shapeSize *= dim;
    }
    return shapeSize;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape,
                    void** deviceAddr, aclDataType dataType, aclTensor** tensor)
{
    int64_t size = GetShapeSize(shape) * sizeof(T);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);

    if (!hostData.empty()) {
        ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);
    }

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    *tensor = aclCreateTensor(
        shape.data(), shape.size(), dataType, strides.data(), 0,
        aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), *deviceAddr);
    return 0;
}

template <typename T>
bool CompareResult(const T* output, const T* golden, int64_t size)
{
    for (int64_t i = 0; i < size; i++) {
        if (output[i] != golden[i]) {
            LOG_PRINT("Mismatch at index %ld: output=%d, golden=%d\n", i, 
                     static_cast<int>(output[i]), static_cast<int>(golden[i]));
            return false;
        }
    }
    return true;
}

struct TestConfig {
    std::vector<int64_t> shapeX;
    std::vector<int64_t> shapeY;
    aclDataType dtype;
    bool expectedEqual;
    bool sameValues;
};

int RunTest(const TestConfig& config, aclrtStream stream)
{
    void* deviceX = nullptr;
    void* deviceY = nullptr;
    void* deviceOut = nullptr;
    aclTensor* tensorX = nullptr;
    aclTensor* tensorY = nullptr;
    aclTensor* tensorOut = nullptr;

    int64_t sizeX = GetShapeSize(config.shapeX);
    int64_t sizeY = GetShapeSize(config.shapeY);

    aclDataType internalDtype = config.dtype;
    if (internalDtype == ACL_BOOL) {
        internalDtype = ACL_UINT8;
    }

    int ret = ACL_SUCCESS;
    
    if (internalDtype == ACL_FLOAT) {
        std::vector<float> hostX(sizeX);
        std::vector<float> hostY(sizeY);
        for (int64_t i = 0; i < sizeX; i++) {
            hostX[i] = static_cast<float>(i % 10);
        }
        for (int64_t i = 0; i < sizeY; i++) {
            if (config.sameValues) {
                hostY[i] = static_cast<float>(i % 10);
            } else {
                hostY[i] = static_cast<float>((i + 1) % 10);
            }
        }
        ret = CreateAclTensor(hostX, config.shapeX, &deviceX, internalDtype, &tensorX);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
        ret = CreateAclTensor(hostY, config.shapeY, &deviceY, internalDtype, &tensorY);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
    } else if (internalDtype == ACL_FLOAT16) {
        std::vector<uint16_t> hostX(sizeX);
        std::vector<uint16_t> hostY(sizeY);
        for (int64_t i = 0; i < sizeX; i++) {
            hostX[i] = static_cast<uint16_t>(i % 10);
        }
        for (int64_t i = 0; i < sizeY; i++) {
            if (config.sameValues) {
                hostY[i] = static_cast<uint16_t>(i % 10);
            } else {
                hostY[i] = static_cast<uint16_t>((i + 1) % 10);
            }
        }
        ret = CreateAclTensor(hostX, config.shapeX, &deviceX, internalDtype, &tensorX);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
        ret = CreateAclTensor(hostY, config.shapeY, &deviceY, internalDtype, &tensorY);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
    } else {
        std::vector<uint8_t> hostX(sizeX);
        std::vector<uint8_t> hostY(sizeY);
        for (int64_t i = 0; i < sizeX; i++) {
            hostX[i] = static_cast<uint8_t>(i % 10);
        }
        for (int64_t i = 0; i < sizeY; i++) {
            if (config.sameValues) {
                hostY[i] = static_cast<uint8_t>(i % 10);
            } else {
                hostY[i] = static_cast<uint8_t>((i + 1) % 10);
            }
        }
        ret = CreateAclTensor(hostX, config.shapeX, &deviceX, internalDtype, &tensorX);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
        ret = CreateAclTensor(hostY, config.shapeY, &deviceY, internalDtype, &tensorY);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
    }

    std::vector<uint8_t> hostOut(1, 0);
    ret = CreateAclTensor(hostOut, {1}, &deviceOut, ACL_BOOL, &tensorOut);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    ret = aclnnMyTensorEqualGetWorkspaceSize(tensorX, tensorY, tensorOut, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnMyTensorEqualGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

    void* workspace = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc workspace failed. ERROR: %d\n", ret); return ret);
    }

    ret = aclnnMyTensorEqual(workspace, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnMyTensorEqual failed. ERROR: %d\n", ret); return ret);

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    uint8_t result = 0;
    ret = aclrtMemcpy(&result, sizeof(result), deviceOut, sizeof(result), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy result failed. ERROR: %d\n", ret); return ret);

    bool actualEqual = (result == 1);
    if (actualEqual == config.expectedEqual) {
        LOG_PRINT("Test PASSED: expected=%d, actual=%d\n", config.expectedEqual, actualEqual);
    } else {
        LOG_PRINT("Test FAILED: expected=%d, actual=%d\n", config.expectedEqual, actualEqual);
    }

    aclDestroyTensor(tensorX);
    aclDestroyTensor(tensorY);
    aclDestroyTensor(tensorOut);
    aclrtFree(deviceX);
    aclrtFree(deviceY);
    aclrtFree(deviceOut);
    if (workspace) {
        aclrtFree(workspace);
    }

    return (actualEqual == config.expectedEqual) ? ACL_SUCCESS : -1;
}

int main()
{
    int32_t deviceId = 0;
    aclrtStream stream;

    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);

    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);

    ret = aclrtCreateStream(&stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);

    std::vector<TestConfig> testCases = {
        {{4, 2}, {4, 2}, ACL_FLOAT, true, true},
        {{4, 2}, {2, 4}, ACL_FLOAT, false, true},
        {{8}, {4, 2}, ACL_FLOAT, false, true},
        {{1, 1, 1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1, 1, 1}, ACL_FLOAT, true, true},
        {{1024, 1024}, {1024, 1024}, ACL_FLOAT16, true, true},
        {{1}, {1}, ACL_INT32, true, true},
        {{2, 3}, {2, 3}, ACL_FLOAT16, true, true},
        {{2, 3}, {2, 3}, ACL_INT8, true, true},
        {{2, 3}, {2, 3}, ACL_BOOL, true, true},
        {{0}, {0}, ACL_FLOAT, true, true},
        {{8}, {8}, ACL_FLOAT, false, false},
        {{16}, {16}, ACL_FLOAT16, false, false},
    };

    int passed = 0;
    int failed = 0;

    for (size_t i = 0; i < testCases.size(); i++) {
        LOG_PRINT("\n=== Test Case %zu ===\n", i + 1);
        ret = RunTest(testCases[i], stream);
        if (ret == ACL_SUCCESS) {
            passed++;
        } else {
            failed++;
        }
    }

    LOG_PRINT("\n=== Summary ===\n");
    LOG_PRINT("Total: %zu, Passed: %d, Failed: %d\n", testCases.size(), passed, failed);

    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    return (failed == 0) ? 0 : -1;
}
