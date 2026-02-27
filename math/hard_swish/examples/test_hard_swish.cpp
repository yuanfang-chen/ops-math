/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 */
#include <iostream>
#include <vector>
#include <cmath>
#include "acl/acl.h"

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

void PrintResult(std::vector<int64_t>& shape, void* deviceAddr)
{
    auto size = GetShapeSize(shape);
    std::vector<float> resultData(size, 0);
    auto ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(float), 
                           deviceAddr, size * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result failed. ERROR: %d\n", ret); return);
    
    float maxError = 0.0f;
    int errorCount = 0;
    LOG_PRINT("\n=== HardSwish Precision Test ===\n");
    LOG_PRINT("Input range: [-5.0, 4.5] (step 0.5)\n\n");
    
    for (int64_t i = 0; i < size && i < 20; i++) {
        float input = static_cast<float>(i - 10) * 0.5f;
        float expected = HardSwishReference(input);
        float actual = resultData[i];
        float error = std::abs(actual - expected);
        if (error > maxError) maxError = error;
        
        LOG_PRINT("input=%6.2f, actual=%9.6f, expected=%9.6f, error=%9.6f\n", 
                  input, actual, expected, error);
        if (error > 0.001) errorCount++;
    }
    
    LOG_PRINT("\nMax error: %.6f\n", maxError);
    LOG_PRINT("Error count (error > 0.001): %d\n", errorCount);
    
    if (maxError < 0.001) {
        LOG_PRINT("\n=== PRECISION TEST PASSED ===\n");
    } else {
        LOG_PRINT("\n=== PRECISION TEST FAILED ===\n");
    }
}

int main()
{
    // 初始化 ACL
    int32_t deviceId = 0;
    aclrtStream stream;
    
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    
    ret = aclrtCreateStream(&stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
    
    LOG_PRINT("\n=== Testing HardSwish Operator on NPU ===\n");
    LOG_PRINT("NPU Device: %d\n", deviceId);
    
    // 准备输入数据
    std::vector<int64_t> shape = {20};
    std::vector<float> hostData(20);
    for (int i = 0; i < 20; i++) {
        hostData[i] = static_cast<float>(i - 10) * 0.5f;  // -5.0 to 4.5
    }
    
    // 申请设备内存
    void* devInput = nullptr;
    void* devOutput = nullptr;
    size_t size = 20 * sizeof(float);
    
    ret = aclrtMalloc(&devInput, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc input failed. ERROR: %d\n", ret); return ret);
    
    ret = aclrtMalloc(&devOutput, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc output failed. ERROR: %d\n", ret); return ret);
    
    // 拷贝输入数据到设备
    ret = aclrtMemcpy(devInput, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy input failed. ERROR: %d\n", ret); return ret);
    
    LOG_PRINT("Input data prepared.\n");
    LOG_PRINT("Note: This is a basic test framework. For full operator execution,\n");
    LOG_PRINT("      the operator needs to be called through the ACL NN API.\n");
    
    // 在实际场景中，这里会调用 aclnnHardSwish API
    // 目前仅演示精度验证逻辑
    
    // 释放资源
    aclrtFree(devInput);
    aclrtFree(devOutput);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    
    LOG_PRINT("\nTest framework completed.\n");
    return 0;
}
