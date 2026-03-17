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
#include "../op_api/aclnn_nan_sum.h"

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
T ComputeNanSumCpu(const std::vector<T>& data)
{
    T sum = 0;
    for (const auto& val : data) {
        if (!std::isnan(static_cast<double>(val))) {
            sum += val;
        }
    }
    return sum;
}

int main()
{
    LOG_PRINT("[TEST] ==== Starting nan_sum test ====\n");
    int32_t deviceId = 0;
    aclrtStream stream;
    LOG_PRINT("[TEST] Calling Init...\n");
    auto ret = Init(deviceId, &stream);
    LOG_PRINT("[TEST] Init returned: %d\n", ret);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    std::vector<int64_t> selfShape = {4, 3};
    std::vector<int64_t> outShape = {4};
    void* selfDeviceAddr = nullptr;
    void* outDeviceAddr = nullptr;
    aclTensor* self = nullptr;
    aclTensor* out = nullptr;
    
    std::vector<float> selfHostData = {
        1.0f, 2.0f, 3.0f,
        NAN, 5.0f, 6.0f,
        7.0f, NAN, 9.0f,
        10.0f, 11.0f, 12.0f
    };
    std::vector<float> outHostData(4, 0.0f);
    std::vector<int64_t> dimsData = {1};
    auto dimsArray = aclCreateIntArray(dimsData.data(), dimsData.size());
    bool keepDim = false;

    // 打印输入信息
    LOG_PRINT("[TEST] Input shape: [%ld, %ld]\n", selfShape[0], selfShape[1]);
    LOG_PRINT("[TEST] dims: [%ld], keepDim: %d\n", dimsData[0], keepDim);
    LOG_PRINT("[TEST] Output shape: [%ld]\n", outShape[0]);

    ret = CreateAclTensor(selfHostData, selfShape, &selfDeviceAddr, aclDataType::ACL_FLOAT, &self);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    
    ret = CreateAclTensor(outHostData, outShape, &outDeviceAddr, aclDataType::ACL_FLOAT, &out);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor;

    LOG_PRINT("[TEST] Calling aclnnNanSumGetWorkspaceSize...\n");
    ret = aclnnNanSumGetWorkspaceSize(self, dimsArray, keepDim, out, &workspaceSize, &executor);
    LOG_PRINT("[TEST] aclnnNanSumGetWorkspaceSize returned: %d\n", ret);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnNanSumGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
    LOG_PRINT("[TEST] aclnnNanSumGetWorkspaceSize success, workspaceSize=%lu\n", workspaceSize);

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }

    LOG_PRINT("[TEST] Calling aclnnNanSum...\n");
    LOG_PRINT("[TEST] workspaceAddr=%p, workspaceSize=%lu, executor=%p, stream=%p\n", 
              workspaceAddr, workspaceSize, (void*)executor, (void*)stream);
    ret = aclnnNanSum(workspaceAddr, workspaceSize, executor, stream);
    LOG_PRINT("[TEST] aclnnNanSum returned: %d\n", ret);
    
    // 获取详细错误信息
    if (ret != ACL_SUCCESS) {
        const char* errMsg = aclGetRecentErrMsg();
        LOG_PRINT("[TEST] Error message: %s\n", errMsg ? errMsg : "null");
    }
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnNanSum failed. ERROR: %d\n", ret); return ret);
    LOG_PRINT("[TEST] aclnnNanSum success\n");

    LOG_PRINT("[TEST] Calling aclrtSynchronizeStream...\n");
    ret = aclrtSynchronizeStream(stream);
    LOG_PRINT("[TEST] aclrtSynchronizeStream returned: %d\n", ret);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);
    LOG_PRINT("[TEST] SynchronizeStream success\n");

    auto size = GetShapeSize(outShape);
    std::vector<float> resultData(size, 0);
    ret = aclrtMemcpy(
        resultData.data(), resultData.size() * sizeof(resultData[0]), outDeviceAddr, size * sizeof(resultData[0]),
        ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
    
    float expectedSum = ComputeNanSumCpu(selfHostData);
    LOG_PRINT("Expected: %f\n", expectedSum);
    for (int64_t i = 0; i < size; i++) {
        LOG_PRINT("result[%ld] is: %f\n", i, resultData[i]);
    }

    bool testPass = true;
    for (int64_t i = 0; i < size; i++) {
        if (std::abs(resultData[i] - expectedSum) > 1e-5) {
            LOG_PRINT("Test FAILED! result[%ld] = %f, expected = %f\n", i, resultData[i], expectedSum);
            testPass = false;
        }
    }
    
    if (testPass) {
        LOG_PRINT("Test PASSED!\n");
    } else {
        LOG_PRINT("Test FAILED!\n");
    }

    aclDestroyTensor(self);
    aclDestroyTensor(out);
    aclDestroyIntArray(dimsArray);
    aclrtFree(selfDeviceAddr);
    aclrtFree(outDeviceAddr);
    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    return testPass ? 0 : 1;
}
