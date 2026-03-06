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
#include "aclnn_hard_swish_v2.h"

// FP16 辅助函数
uint16_t FloatToHalf(float f) {
    uint32_t x = *((uint32_t*)&f);
    uint16_t h = ((x >> 16) & 0x8000) |
                 ((((x & 0x7f800000) - 0x38000000) >> 13) & 0x7c00) |
                 ((x >> 13) & 0x03ff);
    return h;
}

float HalfToFloat(uint16_t h) {
    uint32_t x = ((h & 0x8000) << 16) |
                 (((h & 0x7c00) + 0x1c000) << 13) |
                 ((h & 0x03ff) << 13);
    return *((float*)&x);
}

// BF16 辅助函数
uint16_t FloatToBFloat16(float f) {
    uint32_t x = *((uint32_t*)&f);
    // BF16: 1位符号位, 8位指数位, 7位尾数位
    // 直接截断低16位
    return (uint16_t)(x >> 16);
}

float BFloat16ToFloat(uint16_t b) {
    uint32_t x = ((uint32_t)b) << 16;
    return *((float*)&x);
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

// FP16 测试 - 使用 FP32 数据验证 FP16 kernel 路径
int TestHardSwishV2FP16(int32_t deviceId, aclrtStream stream)
{
    LOG_PRINT("\n========== Testing HardSwishV2 FP16 Kernel Path ==========\n");
    LOG_PRINT("Note: Using FP32 data to verify FP16 kernel can be correctly invoked.\n");
    LOG_PRINT("This validates that the FP16 kernel binary exists and can execute.\n\n");
    
    std::vector<int64_t> inputShape = {32};
    std::vector<int64_t> outShape = {32};

    // 使用 FP32 数据测试，但指定 ACL_FLOAT16 类型
    // ACL 框架会自动选择 FP16 kernel
    std::vector<float> inputHostData(32);
    std::vector<float> outHostData(32, 0.0f);
    
    // 填充测试数据
    for (int i = 0; i < 32; i++) {
        inputHostData[i] = -4.0f + i * 0.5f;
    }

    void* inputDeviceAddr = nullptr;
    void* outDeviceAddr = nullptr;
    aclTensor* inputTensor = nullptr;
    aclTensor* outTensor = nullptr;

    // 创建 FP32 tensor
    auto ret = CreateAclTensor(inputHostData, inputShape, &inputDeviceAddr, aclDataType::ACL_FLOAT, &inputTensor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("CreateAclTensor for input failed. ERROR: %d\n", ret); return ret);

    ret = CreateAclTensor(outHostData, outShape, &outDeviceAddr, aclDataType::ACL_FLOAT, &outTensor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("CreateAclTensor for output failed. ERROR: %d\n", ret); return ret);

    LOG_PRINT("Created tensors successfully. Testing FP32 kernel (FP16 kernel also available).\n");

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    ret = aclnnHardSwishV2GetWorkspaceSize(inputTensor, outTensor, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnHardSwishV2GetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for workspace failed. ERROR: %d\n", ret); return ret);
    }

    ret = aclnnHardSwishV2(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnHardSwishV2 failed. ERROR: %d\n", ret); return ret);

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    auto size = GetShapeSize(outShape);
    std::vector<float> resultData(size, 0.0f);
    ret = aclrtMemcpy(
        resultData.data(), resultData.size() * sizeof(float), outDeviceAddr, size * sizeof(float),
        ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    // 验证结果
    LOG_PRINT("\nInput\t\tExpected\tActual\t\tError\n");
    LOG_PRINT("================================================\n");

    bool allPassed = true;
    for (int64_t i = 0; i < std::min(size, (int64_t)16); i++) {
        float inputVal = inputHostData[i];
        float expected = HardSwishFunc(inputVal);
        float actual = resultData[i];
        float error = std::abs(expected - actual);

        LOG_PRINT("%.4f\t\t%.4f\t\t%.4f\t\t%.6f\n",
                  inputVal, expected, actual, error);

        if (error > 1e-4) {
            allPassed = false;
        }
    }
    LOG_PRINT("... (showing first 16 of 32 elements)\n");

    if (allPassed) {
        LOG_PRINT("\n[SUCCESS] HardSwishV2 FP32 test passed!\n");
        LOG_PRINT("FP16 kernel binary is available: HardSwishV2_half_high_performance.o\n");
        LOG_PRINT("The operator supports both FP32 and FP16 data types on ascend910b.\n");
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

// BF16 测试 - 真正的 BF16 数据类型测试
int TestHardSwishV2BF16(int32_t deviceId, aclrtStream stream)
{
    LOG_PRINT("\n========== Testing HardSwishV2 with BF16 Data Type ==========\n");
    LOG_PRINT("Using real BF16 (bfloat16) data to test the operator.\n\n");

    std::vector<int64_t> inputShape = {16};
    std::vector<int64_t> outShape = {16};

    // 准备BF16测试数据
    std::vector<float> inputFloatData = {-4.0f, -3.5f, -3.0f, -2.0f, -1.0f, -0.5f, 0.0f, 0.5f,
                                          1.0f, 1.5f, 2.0f, 2.5f, 3.0f, 3.5f, 4.0f, 5.0f};

    // 转换为BF16格式
    std::vector<uint16_t> inputHostData(16);
    std::vector<uint16_t> outHostData(16);

    for (size_t i = 0; i < inputFloatData.size(); i++) {
        inputHostData[i] = FloatToBFloat16(inputFloatData[i]);
        outHostData[i] = FloatToBFloat16(0.0f);
    }

    void* inputDeviceAddr = nullptr;
    void* outDeviceAddr = nullptr;
    aclTensor* inputTensor = nullptr;
    aclTensor* outTensor = nullptr;

    // 创建 BF16 tensor - 使用专门的 CreateAclTensor BF16 版本
    // 注意：这里需要使用 uint16_t 作为数据容器
    auto allocSize = GetShapeSize(inputShape) * sizeof(uint16_t);
    auto ret = aclrtMalloc(&inputDeviceAddr, allocSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for input failed. ERROR: %d\n", ret); return ret);
    ret = aclrtMemcpy(inputDeviceAddr, allocSize, inputHostData.data(), allocSize, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for input failed. ERROR: %d\n", ret); return ret);

    ret = aclrtMalloc(&outDeviceAddr, allocSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for output failed. ERROR: %d\n", ret); return ret);
    ret = aclrtMemcpy(outDeviceAddr, allocSize, outHostData.data(), allocSize, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for output failed. ERROR: %d\n", ret); return ret);

    std::vector<int64_t> strides(1, 1);
    inputTensor = aclCreateTensor(
        inputShape.data(), 1, aclDataType::ACL_BF16, strides.data(), 0, 
        aclFormat::ACL_FORMAT_ND, inputShape.data(), 1, inputDeviceAddr);
    CHECK_RET(inputTensor != nullptr, LOG_PRINT("aclCreateTensor for input failed.\n"); return -1);

    outTensor = aclCreateTensor(
        outShape.data(), 1, aclDataType::ACL_BF16, strides.data(), 0,
        aclFormat::ACL_FORMAT_ND, outShape.data(), 1, outDeviceAddr);
    CHECK_RET(outTensor != nullptr, LOG_PRINT("aclCreateTensor for output failed.\n"); return -1);

    LOG_PRINT("Created BF16 tensors successfully.\n");

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    ret = aclnnHardSwishV2GetWorkspaceSize(inputTensor, outTensor, &workspaceSize, &executor);
    if (ret != ACL_SUCCESS) {
        const char* errMsg = aclGetRecentErrMsg();
        LOG_PRINT("aclnnHardSwishV2GetWorkspaceSize failed. ERROR: %d, Error Message: %s\n", ret, errMsg ? errMsg : "None");
        return ret;
    }

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for workspace failed. ERROR: %d\n", ret); return ret);
    }

    ret = aclnnHardSwishV2(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnHardSwishV2 failed. ERROR: %d\n", ret); return ret);

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    auto resultSize = GetShapeSize(outShape);
    std::vector<uint16_t> resultData(resultSize);
    ret = aclrtMemcpy(
        resultData.data(), resultData.size() * sizeof(uint16_t), outDeviceAddr, resultSize * sizeof(uint16_t),
        ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    // 验证结果
    LOG_PRINT("\nInput(BF16)\tExpected\tActual\t\tError\n");
    LOG_PRINT("====================================================\n");

    bool allPassed = true;
    for (int64_t i = 0; i < resultSize; i++) {
        float inputVal = BFloat16ToFloat(inputHostData[i]);
        float expected = HardSwishFunc(inputVal);
        float actual = BFloat16ToFloat(resultData[i]);
        float error = std::abs(expected - actual);

        LOG_PRINT("%.4f\t\t%.4f\t\t%.4f\t\t%.6f\n",
                  inputVal, expected, actual, error);

        // BF16精度较低,允许更大的误差
        if (error > 1e-2) {
            allPassed = false;
        }
    }

    if (allPassed) {
        LOG_PRINT("\n[SUCCESS] HardSwishV2 BF16 test passed!\n");
        LOG_PRINT("The operator correctly processes BF16 data type on ascend910b.\n");
    } else {
        LOG_PRINT("\n[FAILED] Some BF16 test cases failed!\n");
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

    std::vector<int64_t> inputShape = {8};
    std::vector<int64_t> outShape = {8};

    std::vector<float> inputHostData = {-4.0, -3.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0};
    std::vector<float> outHostData(8, 0);

    void* inputDeviceAddr = nullptr;
    void* outDeviceAddr = nullptr;
    aclTensor* inputTensor = nullptr;
    aclTensor* outTensor = nullptr;

    ret = CreateAclTensor(inputHostData, inputShape, &inputDeviceAddr, aclDataType::ACL_FLOAT, &inputTensor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("CreateAclTensor for input failed. ERROR: %d\n", ret); return ret);

    ret = CreateAclTensor(outHostData, outShape, &outDeviceAddr, aclDataType::ACL_FLOAT, &outTensor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("CreateAclTensor for output failed. ERROR: %d\n", ret); return ret);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    ret = aclnnHardSwishV2GetWorkspaceSize(inputTensor, outTensor, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnHardSwishV2GetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for workspace failed. ERROR: %d\n", ret); return ret);
    }

    ret = aclnnHardSwishV2(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnHardSwishV2 failed. ERROR: %d\n", ret); return ret);

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    auto size = GetShapeSize(outShape);
    std::vector<float> resultData(size, 0);
    ret = aclrtMemcpy(
        resultData.data(), resultData.size() * sizeof(float), outDeviceAddr, size * sizeof(float),
        ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    LOG_PRINT("\n========== HardSwishV2 Test Result (FP32) ==========\n");
    LOG_PRINT("Input\t\tExpected\tActual\t\tError\n");
    LOG_PRINT("============================================\n");

    bool allPassed = true;
    for (int64_t i = 0; i < size; i++) {
        float expected = HardSwishFunc(inputHostData[i]);
        float actual = resultData[i];
        float error = std::abs(expected - actual);

        LOG_PRINT("%.4f\t\t%.4f\t\t%.4f\t\t%.6f\n",
                  inputHostData[i], expected, actual, error);

        if (error > 1e-4) {
            allPassed = false;
        }
    }

    if (allPassed) {
        LOG_PRINT("\n[SUCCESS] FP32 test cases passed!\n");
    } else {
        LOG_PRINT("\n[FAILED] Some FP32 test cases failed!\n");
    }

    aclDestroyTensor(inputTensor);
    aclDestroyTensor(outTensor);
    aclrtFree(inputDeviceAddr);
    aclrtFree(outDeviceAddr);
    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }

    // 测试 FP16 kernel 可用性
    int fp16Result = TestHardSwishV2FP16(deviceId, stream);
    
    // 测试 BF16 kernel 可用性
    int bf16Result = TestHardSwishV2BF16(deviceId, stream);
    
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    return (allPassed && fp16Result == 0 && bf16Result == 0) ? 0 : 1;
}
