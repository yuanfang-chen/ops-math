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
 #include "aclnnop/aclnn_floor.h"
 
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
 
 // CPU参考实现
 void CpuFloor(const std::vector<float>& input, std::vector<float>& output)
 {
     for (size_t i = 0; i < input.size(); ++i) {
         output[i] = std::floor(input[i]);
     }
 }
 
 // 验证精度
 bool VerifyResult(const std::vector<float>& gpuResult, const std::vector<float>& cpuResult)
 {
     if (gpuResult.size() != cpuResult.size()) {
         return false;
     }
     
     for (size_t i = 0; i < gpuResult.size(); ++i) {
         if (gpuResult[i] != cpuResult[i]) {
             LOG_PRINT("Verification failed at index %zu: GPU=%.10f, CPU=%.10f\n", 
                      i, gpuResult[i], cpuResult[i]);
             return false;
         }
     }
     return true;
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

void DestroyResource(int32_t deviceId, aclrtStream stream, void* selfDeviceAddr, void* outDeviceAddr, aclTensor* self,
                     aclTensor* out)
{
    if (self != nullptr) aclDestroyTensor(self);
    if (out != nullptr) aclDestroyTensor(out);
    if (selfDeviceAddr != nullptr) aclrtFree(selfDeviceAddr);
    if (outDeviceAddr != nullptr) aclrtFree(outDeviceAddr);
    if (stream != nullptr) aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
}

int ExecuteFloorOp(aclTensor* self, aclTensor* out, aclrtStream stream)
{
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    void* workspaceAddr = nullptr;

    auto ret = aclnnFloorGetWorkspaceSize(self, out, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnFloorGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }

    ret = aclnnFloor(workspaceAddr, workspaceSize, executor, stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclnnFloor failed. ERROR: %d\n", ret);
        if (workspaceSize > 0) aclrtFree(workspaceAddr);
        return ret;
    }

    ret = aclrtSynchronizeStream(stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret);
        if (workspaceSize > 0) aclrtFree(workspaceAddr);
        return ret;
    }

    if (workspaceSize > 0) aclrtFree(workspaceAddr);
    return 0;
}

int main()
{
    int32_t deviceId = 0;
    aclrtStream stream = nullptr;
    void* selfDeviceAddr = nullptr;
    void* outDeviceAddr = nullptr;
    aclTensor* self = nullptr;
    aclTensor* out = nullptr;

    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    std::vector<int64_t> shape = {4, 4};
    int64_t totalElements = GetShapeSize(shape);
    std::vector<float> selfHostData = {1.5f, -2.3f, 3.7f, -4.9f, 5.1f, -6.2f, 7.8f, -8.4f,
                                       9.3f, -10.6f, 11.2f, -12.8f, 13.4f, -14.1f, 15.9f, -16.5f};
    std::vector<float> cpuResult(totalElements);
    CpuFloor(selfHostData, cpuResult);

    ret = CreateAclTensor(selfHostData, shape, &selfDeviceAddr, ACL_FLOAT, &self);
    if (ret != ACL_SUCCESS) {
        DestroyResource(deviceId, stream, selfDeviceAddr, outDeviceAddr, self, out);
        return ret;
    }

    ret = CreateAclTensor(std::vector<float>(totalElements, 0), shape, &outDeviceAddr, ACL_FLOAT, &out);
    if (ret != ACL_SUCCESS) {
        DestroyResource(deviceId, stream, selfDeviceAddr, outDeviceAddr, self, out);
        return ret;
    }

    ret = ExecuteFloorOp(self, out, stream);
    if (ret != ACL_SUCCESS) {
        DestroyResource(deviceId, stream, selfDeviceAddr, outDeviceAddr, self, out);
        return ret;
    }

    std::vector<float> gpuResult(totalElements);
    ret = aclrtMemcpy(gpuResult.data(), gpuResult.size() * sizeof(float), outDeviceAddr, totalElements * sizeof(float),
                      ACL_MEMCPY_DEVICE_TO_HOST);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("copy result failed. ERROR: %d\n", ret);
        DestroyResource(deviceId, stream, selfDeviceAddr, outDeviceAddr, self, out);
        return ret;
    }

    if (!VerifyResult(gpuResult, cpuResult)) {
        LOG_PRINT("ERROR: Verification failed\n");
        ret = -1;
    } else {
        LOG_PRINT("Test passed!\n");
    }

    DestroyResource(deviceId, stream, selfDeviceAddr, outDeviceAddr, self, out);
    return ret;
}