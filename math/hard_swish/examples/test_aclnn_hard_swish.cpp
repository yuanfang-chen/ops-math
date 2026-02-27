/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */
#include <iostream>
#include <vector>
#include <cmath>
#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "opdev/make_op_executor.h"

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

float HardSwishReference(float x)
{
    return x * std::max(0.0f, std::min(6.0f, x + 3.0f)) / 6.0f;
}

void PrintResult(std::vector<int64_t>& shape, void** deviceAddr, aclDataType dataType)
{
    auto size = GetShapeSize(shape);
    if (dataType == ACL_FLOAT) {
        std::vector<float> resultData(size, 0);
        auto ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(float), 
                               *deviceAddr, size * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return);
        
        int errorCount = 0;
        float maxError = 0.0f;
        LOG_PRINT("\n=== FP32 Precision Test ===\n");
        for (int64_t i = 0; i < size && i < 20; i++) {
            float input = static_cast<float>(i - 10) * 0.5f;  // -5.0 to 4.5
            float expected = HardSwishReference(input);
            float actual = resultData[i];
            float error = std::abs(actual - expected);
            if (error > maxError) maxError = error;
            if (i < 10) {
                LOG_PRINT("input=%.2f, actual=%.6f, expected=%.6f, error=%.6f\n", input, actual, expected, error);
            }
            if (error > 0.001) errorCount++;
        }
        LOG_PRINT("Max error: %.6f, Error count (error > 0.001): %d\n", maxError, errorCount);
        if (maxError < 0.001) {
            LOG_PRINT("=== Precision Test PASSED ===\n");
        } else {
            LOG_PRINT("=== Precision Test FAILED ===\n");
        }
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
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, 
                    void** deviceAddr, aclDataType dataType, aclTensor** tensor)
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

    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, 
                              aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), *deviceAddr);
    return 0;
}

// Declare the external L0 API function
namespace l0op {
const aclTensor* HardSwish(const aclTensor* self, aclOpExecutor* executor);
}

int main()
{
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    LOG_PRINT("\n=== Testing HardSwish Operator ===\n");
    
    // Test FP32
    {
        LOG_PRINT("Creating input tensor with shape {20}...\n");
        aclTensor* selfX = nullptr;
        void* selfXDeviceAddr = nullptr;
        std::vector<int64_t> selfXShape = {20};
        std::vector<float> selfXHostData(20);
        for (int i = 0; i < 20; i++) {
            selfXHostData[i] = static_cast<float>(i - 10) * 0.5f;  // -5.0 to 4.5
        }
        ret = CreateAclTensor(selfXHostData, selfXShape, &selfXDeviceAddr, aclDataType::ACL_FLOAT, &selfX);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("CreateAclTensor failed for input\n"); return ret);

        LOG_PRINT("Creating executor...\n");
        aclOpExecutor* executor = nullptr;
        aclrtMalloc((void**)&executor, sizeof(aclOpExecutor), ACL_MEM_MALLOC_HUGE_FIRST);
        
        LOG_PRINT("Calling HardSwish L0 API...\n");
        const aclTensor* outTensor = l0op::HardSwish(selfX, executor);
        CHECK_RET(outTensor != nullptr, LOG_PRINT("HardSwish L0 API failed\n"); return ret);

        LOG_PRINT("Synchronizing stream...\n");
        ret = aclrtSynchronizeStream(stream);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

        // Get output address
        void* outDeviceAddr = nullptr;
        aclGetTensorAddress(outTensor, &outDeviceAddr);
        
        PrintResult(selfXShape, &outDeviceAddr, ACL_FLOAT);

        aclDestroyTensor(selfX);
        aclDestroyTensor(const_cast<aclTensor*>(outTensor));
        aclrtFree(selfXDeviceAddr);
    }

    // Release resources
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    LOG_PRINT("\n=== Test Complete ===\n");
    return 0;
}
