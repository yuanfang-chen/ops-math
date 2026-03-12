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
#include <stdio.h>
#include <stdlib.h>
#include "acl/acl.h"
#include "aclnn_my_apply_adam_w_v2.h"

static void setup_buffer() __attribute__((constructor));
static void setup_buffer() {
    setbuf(stdout, NULL);
    setbuf(stderr, NULL);
}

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
    if (ret != ACL_SUCCESS) {
        printf("aclInit failed. ERROR: %d\n", ret);
        return ret;
    }
    ret = aclrtSetDevice(deviceId);
    if (ret != ACL_SUCCESS) {
        printf("aclrtSetDevice failed. ERROR: %d\n", ret);
        return ret;
    }
    ret = aclrtCreateStream(stream);
    if (ret != ACL_SUCCESS) {
        printf("aclrtCreateStream failed. ERROR: %d\n", ret);
        return ret;
    }
    return 0;
}

template <typename T>
int CreateAclTensor(
    const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr, aclDataType dataType,
    aclTensor** tensor)
{
    int elemSize = 0;
    switch (dataType) {
        case ACL_FLOAT:
            elemSize = sizeof(float);
            break;
        case ACL_INT64:
            elemSize = sizeof(int64_t);
            break;
        default:
            elemSize = sizeof(T);
    }
    auto size = GetShapeSize(shape) * elemSize;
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

int main()
{
    setbuf(stdout, NULL);
    setbuf(stderr, NULL);
    
    printf("=== Starting test ===\n");
    fflush(stdout);
    
    int32_t deviceId = 0;
    aclrtStream stream;
    printf("Calling Init...\n");
    fflush(stdout);
    auto ret = Init(deviceId, &stream);
    if (ret != ACL_SUCCESS) {
        printf("Init acl failed. ERROR: %d\n", ret);
        return ret;
    }
    printf("Init succeeded\n");
    fflush(stdout);

    std::vector<int64_t> shape = {2, 2};
    std::cout << "Creating tensors..." << std::endl;
    
    void* varDeviceAddr = nullptr;
    void* mDeviceAddr = nullptr;
    void* vDeviceAddr = nullptr;
    void* gradDeviceAddr = nullptr;
    void* stepDeviceAddr = nullptr;
    
    aclTensor* var = nullptr;
    aclTensor* m = nullptr;
    aclTensor* v = nullptr;
    aclTensor* grad = nullptr;
    aclTensor* step = nullptr;
    aclTensor* maxGradNorm = nullptr;  // Not used when amsgrad=false
    
    std::vector<float> varHostData = {1.0f, 2.0f, 3.0f, 4.0f};
    std::vector<float> mHostData = {0.0f, 0.0f, 0.0f, 0.0f};
    std::vector<float> vHostData = {0.0f, 0.0f, 0.0f, 0.0f};
    std::vector<float> gradHostData = {0.1f, 0.2f, 0.3f, 0.4f};
    std::vector<float> stepHostData = {1.0f};
    
    ret = CreateAclTensor(varHostData, shape, &varDeviceAddr, aclDataType::ACL_FLOAT, &var);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    printf("Created var tensor: %p, dtype=%d, shape=[2,2]\n", var, ACL_FLOAT);
    fflush(stdout);
    
    ret = CreateAclTensor(mHostData, shape, &mDeviceAddr, aclDataType::ACL_FLOAT, &m);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    printf("Created m tensor: %p, dtype=%d, shape=[2,2]\n", m, ACL_FLOAT);
    fflush(stdout);
    
    ret = CreateAclTensor(vHostData, shape, &vDeviceAddr, aclDataType::ACL_FLOAT, &v);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    printf("Created v tensor: %p, dtype=%d, shape=[2,2]\n", v, ACL_FLOAT);
    fflush(stdout);
    
    ret = CreateAclTensor(gradHostData, shape, &gradDeviceAddr, aclDataType::ACL_FLOAT, &grad);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    printf("Created grad tensor: %p, dtype=%d, shape=[2,2]\n", grad, ACL_FLOAT);
    fflush(stdout);
    
    ret = CreateAclTensor(stepHostData, {1}, &stepDeviceAddr, aclDataType::ACL_FLOAT, &step);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    printf("Created step tensor: %p, dtype=%d, shape=[1]\n", step, ACL_FLOAT);
    fflush(stdout);
    
    float lr = 0.001f;
    float beta1 = 0.9f;
    float beta2 = 0.999f;
    float weight_decay = 0.01f;
    float epsilon = 1e-8f;
    bool amsgrad = false;
    bool maximize = false;
    
    printf("\n=== Parameters ===\n");
    printf("lr=%f, beta1=%f, beta2=%f, weight_decay=%f, epsilon=%f\n", lr, beta1, beta2, weight_decay, epsilon);
    printf("amsgrad=%d, maximize=%d\n", amsgrad, maximize);
    printf("maxGradNorm=%p (nullptr because amsgrad=false)\n", (void*)maxGradNorm);
    fflush(stdout);
    
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    
    printf("\nCalling aclnnMyApplyAdamWV2GetWorkspaceSize...\n");
    fflush(stdout);
    
    ret = aclnnMyApplyAdamWV2GetWorkspaceSize(
        var, m, v, maxGradNorm, grad, step,
        lr, beta1, beta2, weight_decay, epsilon, amsgrad, maximize,
        &workspaceSize, &executor);
    
    printf("After GetWorkspaceSize, ret=%d, workspaceSize=%lu, executor=%p\n", ret, workspaceSize, (void*)executor);
    if (ret != ACL_SUCCESS) {
        printf("aclnnMyApplyAdamWV2GetWorkspaceSize failed. ERROR: %d\n", ret);
        const char* errorMsg = aclGetRecentErrMsg();
        if (errorMsg) {
            printf("Error message: %s\n", errorMsg);
        }
        return ret;
    }
    printf("GetWorkspaceSize succeeded, workspaceSize=%lu, executor=%p\n", workspaceSize, (void*)executor);
    fflush(stdout);
    
    if (executor == nullptr) {
        printf("ERROR: executor is nullptr! Cannot call second stage.\n");
        return -1;
    }
    
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }
    
    printf("Calling aclnnMyApplyAdamWV2...\n");
    ret = aclnnMyApplyAdamWV2(workspaceAddr, workspaceSize, executor, stream);
    if (ret != ACL_SUCCESS) {
        std::cout << "aclnnMyApplyAdamWV2 failed. ERROR: " << ret << std::endl;
        const char* errorMsg = aclGetRecentErrMsg();
        if (errorMsg) {
            std::cout << "Error message: " << errorMsg << std::endl;
        }
        return ret;
    }
    std::cout << "aclnnMyApplyAdamWV2 succeeded" << std::endl;

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    auto size = GetShapeSize(shape);
    std::vector<float> varResultData(size, 0);
    ret = aclrtMemcpy(
        varResultData.data(), varResultData.size() * sizeof(varResultData[0]), 
        varDeviceAddr, size * sizeof(varResultData[0]),
        ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy var result failed. ERROR: %d\n", ret); return ret);
    
    std::vector<float> mResultData(size, 0);
    ret = aclrtMemcpy(
        mResultData.data(), mResultData.size() * sizeof(mResultData[0]), 
        mDeviceAddr, size * sizeof(mResultData[0]),
        ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy m result failed. ERROR: %d\n", ret); return ret);
    
    std::vector<float> vResultData(size, 0);
    ret = aclrtMemcpy(
        vResultData.data(), vResultData.size() * sizeof(vResultData[0]), 
        vDeviceAddr, size * sizeof(vResultData[0]),
        ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy v result failed. ERROR: %d\n", ret); return ret);
    
    LOG_PRINT("\n========== Results ==========\n");
    LOG_PRINT("Input var:    [1.0, 2.0, 3.0, 4.0]\n");
    LOG_PRINT("Input grad:   [0.1, 0.2, 0.3, 0.4]\n");
    LOG_PRINT("\nOutput var:\n");
    for (int64_t i = 0; i < size; i++) {
        LOG_PRINT("  var[%ld] = %f\n", i, varResultData[i]);
    }
    LOG_PRINT("\nOutput m:\n");
    for (int64_t i = 0; i < size; i++) {
        LOG_PRINT("  m[%ld] = %f\n", i, mResultData[i]);
    }
    LOG_PRINT("\nOutput v:\n");
    for (int64_t i = 0; i < size; i++) {
        LOG_PRINT("  v[%ld] = %f\n", i, vResultData[i]);
    }
    LOG_PRINT("================================\n");

    aclDestroyTensor(var);
    aclDestroyTensor(m);
    aclDestroyTensor(v);
    aclDestroyTensor(grad);
    aclDestroyTensor(step);

    aclrtFree(varDeviceAddr);
    aclrtFree(mDeviceAddr);
    aclrtFree(vDeviceAddr);
    aclrtFree(gradDeviceAddr);
    aclrtFree(stepDeviceAddr);
    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return 0;
}
