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
#include "acl/acl.h"
#include "aclnn_my_apply_adamw.h"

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

void PrintOutResult(std::vector<int64_t>& shape, void** deviceAddr, const std::string& name)
{
    auto size = GetShapeSize(shape);
    std::vector<float> resultData(size, 0);
    auto ret = aclrtMemcpy(
        resultData.data(), resultData.size() * sizeof(resultData[0]), *deviceAddr, size * sizeof(resultData[0]),
        ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return);
    
    LOG_PRINT("%s output (first 10 elements):\n", name.c_str());
    for (int64_t i = 0; i < std::min(size, 10L); i++) {
        LOG_PRINT("  %s[%ld] = %f\n", name.c_str(), i, resultData[i]);
    }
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

int main()
{
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    std::vector<int64_t> shape = {32, 4, 4, 4};
    int64_t totalSize = GetShapeSize(shape);
    
    aclTensor* var = nullptr;
    void* varDeviceAddr = nullptr;
    std::vector<float> varHostData(totalSize, 1.0f);
    for (int64_t i = 0; i < totalSize; i++) {
        varHostData[i] = 0.5f + i * 0.001f;
    }
    ret = CreateAclTensor(varHostData, shape, &varDeviceAddr, aclDataType::ACL_FLOAT, &var);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    aclTensor* grad = nullptr;
    void* gradDeviceAddr = nullptr;
    std::vector<float> gradHostData(totalSize, 0.01f);
    for (int64_t i = 0; i < totalSize; i++) {
        gradHostData[i] = 0.01f + i * 0.0001f;
    }
    ret = CreateAclTensor(gradHostData, shape, &gradDeviceAddr, aclDataType::ACL_FLOAT, &grad);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    aclTensor* expAvg = nullptr;
    void* expAvgDeviceAddr = nullptr;
    std::vector<float> expAvgHostData(totalSize, 0.0f);
    ret = CreateAclTensor(expAvgHostData, shape, &expAvgDeviceAddr, aclDataType::ACL_FLOAT, &expAvg);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    aclTensor* expAvgSq = nullptr;
    void* expAvgSqDeviceAddr = nullptr;
    std::vector<float> expAvgSqHostData(totalSize, 0.0f);
    ret = CreateAclTensor(expAvgSqHostData, shape, &expAvgSqDeviceAddr, aclDataType::ACL_FLOAT, &expAvgSq);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    double learningRate = 0.001;
    double beta1 = 0.9;
    double beta2 = 0.999;
    double epsilon = 1e-8;
    double weightDecay = 0.01;
    int64_t step = 1;

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor;

    ret = aclnnMyApplyAdamwGetWorkspaceSize(
        var, grad, expAvg, expAvgSq,
        learningRate, beta1, beta2, epsilon, weightDecay, step,
        var, expAvg, expAvgSq,
        &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnMyApplyAdamwGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

    void* workspaceAddr = nullptr;
    if (workspaceSize > static_cast<uint64_t>(0)) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }

    ret = aclnnMyApplyAdamw(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnMyApplyAdamw failed. ERROR: %d\n", ret); return ret);

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    LOG_PRINT("\n=== MyApplyAdamw Execution Results ===\n");
    LOG_PRINT("Input shape: [%ld, %ld, %ld, %ld], total elements: %ld\n", 
              shape[0], shape[1], shape[2], shape[3], totalSize);
    LOG_PRINT("Hyperparameters: lr=%f, beta1=%f, beta2=%f, eps=%e, weight_decay=%f, step=%ld\n\n",
              learningRate, beta1, beta2, epsilon, weightDecay, step);
    
    PrintOutResult(shape, &varDeviceAddr, "var (updated parameter)");
    PrintOutResult(shape, &expAvgDeviceAddr, "exp_avg (updated first moment)");
    PrintOutResult(shape, &expAvgSqDeviceAddr, "exp_avg_sq (updated second moment)");

    aclDestroyTensor(var);
    aclDestroyTensor(grad);
    aclDestroyTensor(expAvg);
    aclDestroyTensor(expAvgSq);

    aclrtFree(varDeviceAddr);
    aclrtFree(gradDeviceAddr);
    aclrtFree(expAvgDeviceAddr);
    aclrtFree(expAvgSqDeviceAddr);
    if (workspaceSize > static_cast<uint64_t>(0)) {
        aclrtFree(workspaceAddr);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);

    aclFinalize();

    LOG_PRINT("\n✅ MyApplyAdamw operator executed successfully!\n");
    return 0;
}
