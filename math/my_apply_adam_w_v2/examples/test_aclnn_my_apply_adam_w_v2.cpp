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

// Helper function to print tensor info
void PrintTensorInfo(const char* name, const aclTensor* tensor) {
    if (tensor == nullptr) {
        printf("[DEBUG] %s: tensor is NULL\n", name);
        return;
    }
    printf("[DEBUG] %s tensor ptr: %p\n", name, (void*)tensor);
}

// 在任何函数之前设置缓冲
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
    // 固定写法，资源初始化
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
    // 根据 dataType 计算实际内存大小，而不是使用 sizeof(T)
    int elemSize = 0;
    switch (dataType) {
        case ACL_FLOAT:
            elemSize = sizeof(float);
            break;
        case ACL_INT64:
            elemSize = sizeof(int64_t);
            break;
        case ACL_INT32:
            elemSize = sizeof(int32_t);
            break;
        case ACL_INT16:
            elemSize = sizeof(int16_t);
            break;
        case ACL_INT8:
            elemSize = sizeof(int8_t);
            break;
        default:
            elemSize = sizeof(T);
    }
    auto size = GetShapeSize(shape) * elemSize;
    // 调用aclrtMalloc申请device侧内存
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    // 调用aclrtMemcpy将host侧数据拷贝到device侧内存上
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    // 计算连续tensor的strides
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    // 调用aclCreateTensor接口创建aclTensor
    *tensor = aclCreateTensor(
        shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(),
        *deviceAddr);
    return 0;
}

int main()
{
    // 禁用输出缓冲，确保所有输出立即显示
    setbuf(stdout, NULL);
    setbuf(stderr, NULL);
    
    printf("=== Starting test ===\n");
    fflush(stdout);
    
    // 1. （固定写法）device/stream初始化，参考acl API手册
    // 根据自己的实际device填写deviceId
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

    // 2. 构造输入与输出
    // AdamW 优化器测试：使用一个简单的 2x2 矩阵
    std::vector<int64_t> shape = {2, 2};
    std::cout << "Creating tensors..." << std::endl;
    
    // 输入tensor地址
    void* varDeviceAddr = nullptr;
    void* mDeviceAddr = nullptr;
    void* vDeviceAddr = nullptr;
    void* gradDeviceAddr = nullptr;
    void* stepDeviceAddr = nullptr;
    
    // max_grad_norm：amsgrad=true 时才需要创建
    void* maxGradNormDeviceAddr = nullptr;
    
    // aclTensor指针 - 使用非const以便创建tensor
    aclTensor* var = nullptr;
    aclTensor* m = nullptr;
    aclTensor* v = nullptr;
    aclTensor* grad = nullptr;  // 使用非const
    aclTensor* step = nullptr;
    aclTensor* maxGradNorm = nullptr;
    
    // 准备host数据
    std::vector<float> varHostData = {1.0, 2.0, 3.0, 4.0};
    std::vector<float> mHostData = {0.0, 0.0, 0.0, 0.0};  // 初始一阶动量
    std::vector<float> vHostData = {0.0, 0.0, 0.0, 0.0};  // 初始二阶动量
    std::vector<float> gradHostData = {0.1, 0.2, 0.3, 0.4};  // 梯度
    // step 使用 float32 类型
    std::vector<float> stepHostData = {1.0f};
    
    // 创建 aclTensor - 按正确顺序
    ret = CreateAclTensor(varHostData, shape, &varDeviceAddr, aclDataType::ACL_FLOAT, &var);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    printf("Created var tensor: %p, dtype=%d, shape=[%ld,%ld]\n", var, ACL_FLOAT, shape[0], shape[1]);
    fflush(stdout);
    
    ret = CreateAclTensor(mHostData, shape, &mDeviceAddr, aclDataType::ACL_FLOAT, &m);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    printf("Created m tensor: %p, dtype=%d, shape=[%ld,%ld]\n", m, ACL_FLOAT, shape[0], shape[1]);
    fflush(stdout);
    
    ret = CreateAclTensor(vHostData, shape, &vDeviceAddr, aclDataType::ACL_FLOAT, &v);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    printf("Created v tensor: %p, dtype=%d, shape=[%ld,%ld]\n", v, ACL_FLOAT, shape[0], shape[1]);
    fflush(stdout);
    
    ret = CreateAclTensor(gradHostData, shape, &gradDeviceAddr, aclDataType::ACL_FLOAT, &grad);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    printf("Created grad tensor: %p, dtype=%d, shape=[%ld,%ld]\n", grad, ACL_FLOAT, shape[0], shape[1]);
    fflush(stdout);
    
    ret = CreateAclTensor(stepHostData, {1}, &stepDeviceAddr, aclDataType::ACL_FLOAT, &step);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    printf("Created step tensor: %p, dtype=%d, shape=[1]\n", step, ACL_FLOAT);
    fflush(stdout);
    
    // max_grad_norm 仅在 amsgrad=true 时创建
    bool amsgrad = false;
    if (amsgrad) {
        // 创建 max_grad_norm tensor
        std::vector<float> maxGradNormHostData = {0.0, 0.0, 0.0, 0.0};
        ret = CreateAclTensor(maxGradNormHostData, shape, &maxGradNormDeviceAddr, aclDataType::ACL_FLOAT, &maxGradNorm);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
    }
    
    // 3. 定义超参数
    double lr = 0.001;
    double beta1 = 0.9;
    double beta2 = 0.999;
    double weight_decay = 0.01;
    double epsilon = 1e-8;
    bool maximize = false;
    
    // 打印参数信息
    printf("\n========== Parameters ==========\n");
    printf("[DEBUG] lr=%f\n", lr);
    printf("[DEBUG] beta1=%f\n", beta1);
    printf("[DEBUG] beta2=%f\n", beta2);
    printf("[DEBUG] weight_decay=%f\n", weight_decay);
    printf("[DEBUG] epsilon=%f\n", epsilon);
    printf("[DEBUG] amsgrad=%d\n", amsgrad);
    printf("[DEBUG] maximize=%d\n", maximize);
    printf("================================\n\n");
    fflush(stdout);
    
    // 4. 调用CANN算子库API
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;  // 必须初始化为 nullptr
    
    // 打印 tensor 信息
    printf("\n========== Tensor Info ==========\n");
    PrintTensorInfo("var", var);
    PrintTensorInfo("m", m);
    PrintTensorInfo("v", v);
    PrintTensorInfo("grad", grad);
    PrintTensorInfo("step", step);
    PrintTensorInfo("maxGradNorm", maxGradNorm);
    printf("==================================\n\n");
    fflush(stdout);
    
    printf("DEBUG: var=%p, m=%p, v=%p, grad=%p, step=%p, maxGradNorm=%p\n", 
           (void*)var, (void*)m, (void*)v, (void*)grad, (void*)step, (void*)maxGradNorm);
    
    // 调用aclnnMyApplyAdamWV2第一段接口
    printf("Calling aclnnMyApplyAdamWV2GetWorkspaceSize...\n");
    ret = aclnnMyApplyAdamWV2GetWorkspaceSize(
        var, m, v, grad, step, maxGradNorm,
        lr, beta1, beta2, weight_decay, epsilon, amsgrad, maximize,
        &workspaceSize, &executor);
    printf("After GetWorkspaceSize, ret=%d, workspaceSize=%lu, executor=%p\n", ret, workspaceSize, (void*)executor);
    if (ret != ACL_SUCCESS) {
        printf("aclnnMyApplyAdamWV2GetWorkspaceSize failed. ERROR: %d\n", ret);
        // Try to get more error info
        const char* errorMsg = aclGetRecentErrMsg();
        if (errorMsg) {
            printf("Error message: %s\n", errorMsg);
        }
        return ret;
    }
    printf("GetWorkspaceSize succeeded, workspaceSize=%lu\n", workspaceSize);
    fflush(stdout);
    
    // 根据第一段接口计算出的workspaceSize申请device内存
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }
    
    // 调用aclnnMyApplyAdamWV2第二段接口
    std::cout << "Calling aclnnMyApplyAdamWV2..." << std::endl;
    ret = aclnnMyApplyAdamWV2(workspaceAddr, workspaceSize, executor, stream);
    if (ret != ACL_SUCCESS) {
        std::cout << "aclnnMyApplyAdamWV2 failed. ERROR: " << ret << std::endl;
        // Try to get more error info
        const char* errorMsg = aclGetRecentErrMsg();
        if (errorMsg) {
            std::cout << "Error message: " << errorMsg << std::endl;
        }
        return ret;
    }
    std::cout << "aclnnMyApplyAdamWV2 succeeded" << std::endl;

    // 5. （固定写法）同步等待任务执行结束
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    // 6. 获取输出的值，将device侧内存上的结果拷贝至host侧
    auto size = GetShapeSize(shape);
    std::vector<float> varResultData(size, 0);
    ret = aclrtMemcpy(
        varResultData.data(), varResultData.size() * sizeof(varResultData[0]), 
        varDeviceAddr, size * sizeof(varResultData[0]),
        ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy var result from device to host failed. ERROR: %d\n", ret); return ret);
    
    std::vector<float> mResultData(size, 0);
    ret = aclrtMemcpy(
        mResultData.data(), mResultData.size() * sizeof(mResultData[0]), 
        mDeviceAddr, size * sizeof(mResultData[0]),
        ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy m result from device to host failed. ERROR: %d\n", ret); return ret);
    
    std::vector<float> vResultData(size, 0);
    ret = aclrtMemcpy(
        vResultData.data(), vResultData.size() * sizeof(vResultData[0]), 
        vDeviceAddr, size * sizeof(vResultData[0]),
        ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy v result from device to host failed. ERROR: %d\n", ret); return ret);
    
    // 打印结果
    LOG_PRINT("\n========== AdamW Optimization Results ==========\n");
    LOG_PRINT("Input var:    [1.0, 2.0, 3.0, 4.0]\n");
    LOG_PRINT("Input grad:   [0.1, 0.2, 0.3, 0.4]\n");
    LOG_PRINT("Parameters: lr=%f, beta1=%f, beta2=%f, weight_decay=%f\n", lr, beta1, beta2, weight_decay);
    LOG_PRINT("\nOutput var:\n");
    for (int64_t i = 0; i < size; i++) {
        LOG_PRINT("  var[%ld] = %f\n", i, varResultData[i]);
    }
    LOG_PRINT("\nOutput m (first moment):\n");
    for (int64_t i = 0; i < size; i++) {
        LOG_PRINT("  m[%ld] = %f\n", i, mResultData[i]);
    }
    LOG_PRINT("\nOutput v (second moment):\n");
    for (int64_t i = 0; i < size; i++) {
        LOG_PRINT("  v[%ld] = %f\n", i, vResultData[i]);
    }
    LOG_PRINT("================================================\n");

    // 7. 释放aclTensor
    aclDestroyTensor(var);
    aclDestroyTensor(m);
    aclDestroyTensor(v);
    aclDestroyTensor(grad);
    aclDestroyTensor(step);

    // 8. 释放device资源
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
