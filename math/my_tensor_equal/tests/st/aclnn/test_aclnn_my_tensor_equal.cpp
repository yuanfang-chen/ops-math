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
    int64_t shapeSize = GetShapeSize(shape);
    int64_t size = shapeSize * sizeof(T);
    // 对于空 tensor，分配 1 字节避免 aclrtMalloc(0) 失败
    int64_t allocSize = (size == 0) ? 1 : size;
    auto ret = aclrtMalloc(deviceAddr, allocSize, ACL_MEM_MALLOC_HUGE_FIRST);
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
    bool expectError;
    int32_t expectedErrorCode;
    const char* caseName;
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
    } else if (internalDtype == ACL_BF16) {
        std::vector<uint16_t> hostX(sizeX);
        std::vector<uint16_t> hostY(sizeY);
        for (int64_t i = 0; i < sizeX; i++) {
            hostX[i] = static_cast<uint16_t>(i % 10);
        }
        for (int64_t i = 0; i < sizeY; i++) {
            hostY[i] = static_cast<uint16_t>(i % 10);
        }
        ret = CreateAclTensor(hostX, config.shapeX, &deviceX, ACL_BF16, &tensorX);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
        ret = CreateAclTensor(hostY, config.shapeY, &deviceY, ACL_BF16, &tensorY);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
    } else if (internalDtype == ACL_INT8) {
        std::vector<int8_t> hostX(sizeX);
        std::vector<int8_t> hostY(sizeY);
        for (int64_t i = 0; i < sizeX; i++) {
            hostX[i] = static_cast<int8_t>(i % 10);
        }
        for (int64_t i = 0; i < sizeY; i++) {
            hostY[i] = static_cast<int8_t>(i % 10);
        }
        ret = CreateAclTensor(hostX, config.shapeX, &deviceX, ACL_INT8, &tensorX);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
        ret = CreateAclTensor(hostY, config.shapeY, &deviceY, ACL_INT8, &tensorY);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
    } else if (internalDtype == ACL_UINT8) {
        std::vector<uint8_t> hostX(sizeX);
        std::vector<uint8_t> hostY(sizeY);
        for (int64_t i = 0; i < sizeX; i++) {
            hostX[i] = static_cast<uint8_t>(i % 10);
        }
        for (int64_t i = 0; i < sizeY; i++) {
            hostY[i] = static_cast<uint8_t>(i % 10);
        }
        ret = CreateAclTensor(hostX, config.shapeX, &deviceX, ACL_UINT8, &tensorX);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
        ret = CreateAclTensor(hostY, config.shapeY, &deviceY, ACL_UINT8, &tensorY);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
    } else if (internalDtype == ACL_INT16) {
        std::vector<int16_t> hostX(sizeX);
        std::vector<int16_t> hostY(sizeY);
        for (int64_t i = 0; i < sizeX; i++) {
            hostX[i] = static_cast<int16_t>(i % 10);
        }
        for (int64_t i = 0; i < sizeY; i++) {
            hostY[i] = static_cast<int16_t>(i % 10);
        }
        ret = CreateAclTensor(hostX, config.shapeX, &deviceX, ACL_INT16, &tensorX);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
        ret = CreateAclTensor(hostY, config.shapeY, &deviceY, ACL_INT16, &tensorY);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
    } else if (internalDtype == ACL_UINT16) {
        std::vector<uint16_t> hostX(sizeX);
        std::vector<uint16_t> hostY(sizeY);
        for (int64_t i = 0; i < sizeX; i++) {
            hostX[i] = static_cast<uint16_t>(i % 10);
        }
        for (int64_t i = 0; i < sizeY; i++) {
            hostY[i] = static_cast<uint16_t>(i % 10);
        }
        ret = CreateAclTensor(hostX, config.shapeX, &deviceX, ACL_UINT16, &tensorX);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
        ret = CreateAclTensor(hostY, config.shapeY, &deviceY, ACL_UINT16, &tensorY);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
    } else if (internalDtype == ACL_INT32) {
        std::vector<int32_t> hostX(sizeX);
        std::vector<int32_t> hostY(sizeY);
        for (int64_t i = 0; i < sizeX; i++) {
            hostX[i] = static_cast<int32_t>(i % 10);
        }
        for (int64_t i = 0; i < sizeY; i++) {
            hostY[i] = static_cast<int32_t>(i % 10);
        }
        ret = CreateAclTensor(hostX, config.shapeX, &deviceX, ACL_INT32, &tensorX);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
        ret = CreateAclTensor(hostY, config.shapeY, &deviceY, ACL_INT32, &tensorY);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
    } else if (internalDtype == ACL_UINT32) {
        std::vector<uint32_t> hostX(sizeX);
        std::vector<uint32_t> hostY(sizeY);
        for (int64_t i = 0; i < sizeX; i++) {
            hostX[i] = static_cast<uint32_t>(i % 10);
        }
        for (int64_t i = 0; i < sizeY; i++) {
            hostY[i] = static_cast<uint32_t>(i % 10);
        }
        ret = CreateAclTensor(hostX, config.shapeX, &deviceX, ACL_UINT32, &tensorX);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
        ret = CreateAclTensor(hostY, config.shapeY, &deviceY, ACL_UINT32, &tensorY);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
    } else if (internalDtype == ACL_INT64) {
        std::vector<int64_t> hostX(sizeX);
        std::vector<int64_t> hostY(sizeY);
        for (int64_t i = 0; i < sizeX; i++) {
            hostX[i] = static_cast<int64_t>(i % 10);
        }
        for (int64_t i = 0; i < sizeY; i++) {
            hostY[i] = static_cast<int64_t>(i % 10);
        }
        ret = CreateAclTensor(hostX, config.shapeX, &deviceX, ACL_INT64, &tensorX);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
        ret = CreateAclTensor(hostY, config.shapeY, &deviceY, ACL_INT64, &tensorY);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
    } else if (internalDtype == ACL_UINT64) {
        std::vector<uint64_t> hostX(sizeX);
        std::vector<uint64_t> hostY(sizeY);
        for (int64_t i = 0; i < sizeX; i++) {
            hostX[i] = static_cast<uint64_t>(i % 10);
        }
        for (int64_t i = 0; i < sizeY; i++) {
            hostY[i] = static_cast<uint64_t>(i % 10);
        }
        ret = CreateAclTensor(hostX, config.shapeX, &deviceX, ACL_UINT64, &tensorX);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
        ret = CreateAclTensor(hostY, config.shapeY, &deviceY, ACL_UINT64, &tensorY);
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

    LOG_PRINT("Calling aclnnMyTensorEqualGetWorkspaceSize...\n");
    LOG_PRINT("  tensorX: shape size=%ld, dtype=%d\n", GetShapeSize(config.shapeX), config.dtype);
    LOG_PRINT("  tensorY: shape size=%ld, dtype=%d\n", GetShapeSize(config.shapeY), config.dtype);
    
    ret = aclnnMyTensorEqualGetWorkspaceSize(tensorX, tensorY, tensorOut, &workspaceSize, &executor);
    LOG_PRINT("aclnnMyTensorEqualGetWorkspaceSize returned: ret=%d, workspaceSize=%lu\n", ret, workspaceSize);
    
    if (config.expectError) {
        if (ret == config.expectedErrorCode) {
            LOG_PRINT("Test PASSED (expected error): expected error code %d, got %d\n", config.expectedErrorCode, ret);
            aclDestroyTensor(tensorX);
            aclDestroyTensor(tensorY);
            aclDestroyTensor(tensorOut);
            aclrtFree(deviceX);
            aclrtFree(deviceY);
            aclrtFree(deviceOut);
            return ACL_SUCCESS;
        } else {
            LOG_PRINT("Test FAILED: expected error code %d, got %d\n", config.expectedErrorCode, ret);
            aclDestroyTensor(tensorX);
            aclDestroyTensor(tensorY);
            aclDestroyTensor(tensorOut);
            aclrtFree(deviceX);
            aclrtFree(deviceY);
            aclrtFree(deviceOut);
            return -1;
        }
    }
    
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

    std::vector<TestConfig> testCases;
    
    // ========== Phase 1: 基础功能测试 ==========
    testCases.push_back({{4, 2}, {4, 2}, ACL_FLOAT, true, true, false, 0, "P1-FP32-equal-2D"});
    testCases.push_back({{4, 2}, {2, 4}, ACL_FLOAT, false, true, false, 0, "P1-FP32-shape-diff"});
    testCases.push_back({{8}, {4, 2}, ACL_FLOAT, false, true, false, 0, "P1-FP32-shape-diff-1D-2D"});
    testCases.push_back({{1, 1, 1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1, 1, 1}, ACL_FLOAT, true, true, false, 0, "P1-FP32-8D"});
    testCases.push_back({{1024, 1024}, {1024, 1024}, ACL_FLOAT16, true, true, false, 0, "P1-FP16-large"});
    testCases.push_back({{1}, {1}, ACL_INT32, true, true, false, 0, "P1-INT32-equal"});
    testCases.push_back({{2, 3}, {2, 3}, ACL_FLOAT16, true, true, false, 0, "P1-FP16-equal-2D"});
    testCases.push_back({{2, 3}, {2, 3}, ACL_INT8, true, true, false, 0, "P1-INT8-equal"});
    testCases.push_back({{2, 3}, {2, 3}, ACL_BOOL, true, true, true, 161002, "P1-BOOL-unsupported"});
    testCases.push_back({{0}, {0}, ACL_FLOAT, true, true, false, 0, "P1-FP32-empty"});
    testCases.push_back({{8}, {8}, ACL_FLOAT, false, false, false, 0, "P1-FP32-value-diff"});
    testCases.push_back({{16}, {16}, ACL_FLOAT16, false, false, false, 0, "P1-FP16-value-diff"});
    
    // ========== Phase 2: 整型数据类型测试（INT8/INT16/INT32 已支持）==========
    testCases.push_back({{16}, {16}, ACL_INT8, true, true, false, 0, "P2-INT8-equal"});
    testCases.push_back({{16}, {16}, ACL_UINT8, true, true, true, 161002, "P2-UINT8-unsupported"});
    testCases.push_back({{16}, {16}, ACL_INT16, true, true, false, 0, "P2-INT16-equal"});
    testCases.push_back({{16}, {16}, ACL_UINT16, true, true, true, 161002, "P2-UINT16-unsupported"});
    testCases.push_back({{16}, {16}, ACL_INT32, true, true, false, 0, "P2-INT32-equal"});
    testCases.push_back({{16}, {16}, ACL_UINT32, true, true, true, 161002, "P2-UINT32-unsupported"});
    testCases.push_back({{16}, {16}, ACL_INT64, true, true, true, 161002, "P2-INT64-unsupported"});
    testCases.push_back({{16}, {16}, ACL_UINT64, true, true, true, 161002, "P2-UINT64-unsupported"});
    testCases.push_back({{16}, {16}, ACL_BOOL, true, true, true, 161002, "P2-BOOL-unsupported"});
    
    // ========== Phase 2: BF16 数据类型测试（预期返回错误码）==========
    testCases.push_back({{16}, {16}, ACL_BF16, true, true, true, 161002, "P2-BF16-unsupported"});
    testCases.push_back({{32, 32}, {32, 32}, ACL_BF16, true, true, true, 161002, "P2-BF16-2D-unsupported"});
    
    // ========== Phase 2: 边界条件测试（FP16/FP32）==========
    testCases.push_back({{1}, {1}, ACL_FLOAT, true, true, false, 0, "P2-FP32-single-element-equal"});
    testCases.push_back({{1}, {1}, ACL_FLOAT, false, false, false, 0, "P2-FP32-single-element-diff"});
    testCases.push_back({{1}, {1}, ACL_FLOAT16, true, true, false, 0, "P2-FP16-single-element-equal"});
    testCases.push_back({{1}, {1}, ACL_FLOAT16, false, false, false, 0, "P2-FP16-single-element-diff"});
    
    testCases.push_back({{1000}, {1000}, ACL_FLOAT, false, false, false, 0, "P2-FP32-last-element-diff"});
    testCases.push_back({{1000}, {1000}, ACL_FLOAT16, false, false, false, 0, "P2-FP16-last-element-diff"});
    
    testCases.push_back({{2048, 2048}, {2048, 2048}, ACL_FLOAT, true, true, false, 0, "P2-FP32-4M-elements"});
    testCases.push_back({{2048, 2048}, {2048, 2048}, ACL_FLOAT16, true, true, false, 0, "P2-FP16-4M-elements"});
    
    testCases.push_back({{2, 3, 4, 5}, {2, 3, 4, 5}, ACL_FLOAT, true, true, false, 0, "P2-FP32-4D-equal"});
    testCases.push_back({{2, 3, 4, 5}, {2, 3, 4, 5}, ACL_FLOAT16, true, true, false, 0, "P2-FP16-4D-equal"});
    
    testCases.push_back({{0, 0}, {0, 0}, ACL_FLOAT, true, true, false, 0, "P2-FP32-empty-2D"});
    testCases.push_back({{0, 5, 5}, {0, 5, 5}, ACL_FLOAT, true, true, false, 0, "P2-FP32-empty-leading-dim"});
    
    testCases.push_back({{17}, {17}, ACL_FLOAT, true, true, false, 0, "P2-FP32-non-aligned-17"});
    testCases.push_back({{31}, {31}, ACL_FLOAT16, true, true, false, 0, "P2-FP16-non-aligned-31"});
    testCases.push_back({{99}, {99}, ACL_FLOAT, true, true, false, 0, "P2-FP32-non-aligned-99"});
    
    // ========== Phase 3: 性能测试用例 ==========
    testCases.push_back({{4096, 4096}, {4096, 4096}, ACL_FLOAT, true, true, false, 0, "P3-FP32-perf-16M-elements"});
    testCases.push_back({{4096, 4096}, {4096, 4096}, ACL_FLOAT16, true, true, false, 0, "P3-FP16-perf-16M-elements"});
    testCases.push_back({{2048, 2048}, {2048, 2048}, ACL_INT32, true, true, false, 0, "P3-INT32-perf-4M-elements"});
    testCases.push_back({{128, 128, 128}, {128, 128, 128}, ACL_FLOAT, true, true, false, 0, "P3-FP32-perf-3D-2M-elements"});
    testCases.push_back({{128, 128, 128}, {128, 128, 128}, ACL_FLOAT16, true, true, false, 0, "P3-FP16-perf-3D-2M-elements"});

    int passed = 0;
    int failed = 0;

    for (size_t i = 0; i < testCases.size(); i++) {
        LOG_PRINT("\n=== Test Case %zu: %s ===\n", i + 1, testCases[i].caseName);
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
