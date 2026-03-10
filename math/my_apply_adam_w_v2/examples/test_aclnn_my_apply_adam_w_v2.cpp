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
#include "aclnn_my_apply_adam_w_v2.h"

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
    std::cout << "=== Starting test ===" << std::endl;
    
    // 1. （固定写法）device/stream初始化，参考acl API手册
    // 根据自己的实际device填写deviceId
    int32_t deviceId = 0;
    aclrtStream stream;
    std::cout << "Calling Init..." << std::endl;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);
    std::cout << "Init succeeded" << std::endl;

    // 2. 构造输入与输出
    // AdamW 优化器测试：使用一个简单的 2x2 矩阵
    std::vector<int64_t> shape = {2, 2};
    
    // 输入tensor地址
    void* varDeviceAddr = nullptr;
    void* mDeviceAddr = nullptr;
    void* vDeviceAddr = nullptr;
    void* gradDeviceAddr = nullptr;
    void* stepDeviceAddr = nullptr;
    
    // 可选：max_grad_norm (amsgrad=false时为nullptr)
    void* maxGradNormDeviceAddr = nullptr;
    
    // aclTensor指针
    aclTensor* var = nullptr;
    aclTensor* m = nullptr;
    aclTensor* v = nullptr;
    aclTensor* grad = nullptr;
    aclTensor* step = nullptr;
    aclTensor* maxGradNorm = nullptr;
    
    // 准备host数据
    std::vector<float> varHostData = {1.0, 2.0, 3.0, 4.0};
    std::vector<float> mHostData = {0.0, 0.0, 0.0, 0.0};  // 初始一阶动量
    std::vector<float> vHostData = {0.0, 0.0, 0.0, 0.0};  // 初始二阶动量
    std::vector<float> gradHostData = {0.1, 0.2, 0.3, 0.4};  // 梯度
    // step 必须是 int64 类型（与算子 binary config 一致）
    std::vector<int64_t> stepHostData = {1};
    
    // 创建 aclTensor
    ret = CreateAclTensor(varHostData, shape, &varDeviceAddr, aclDataType::ACL_FLOAT, &var);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    
    ret = CreateAclTensor(mHostData, shape, &mDeviceAddr, aclDataType::ACL_FLOAT, &m);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    
    ret = CreateAclTensor(vHostData, shape, &vDeviceAddr, aclDataType::ACL_FLOAT, &v);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    
    ret = CreateAclTensor(gradHostData, shape, &gradDeviceAddr, aclDataType::ACL_FLOAT, &grad);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    
    ret = CreateAclTensor(stepHostData, {1}, &stepDeviceAddr, aclDataType::ACL_INT64, &step);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    
    // 3. 定义超参数
    double lr = 0.001;
    double beta1 = 0.9;
    double beta2 = 0.999;
    double weight_decay = 0.01;
    double epsilon = 1e-8;
    bool amsgrad = false;
    bool maximize = false;
    
    // 4. 调用CANN算子库API
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor;
    
    // 调用aclnnMyApplyAdamWV2第一段接口
    std::cout << "Calling aclnnMyApplyAdamWV2GetWorkspaceSize..." << std::endl;
    ret = aclnnMyApplyAdamWV2GetWorkspaceSize(
        var, m, v, grad, step, maxGradNorm,
        lr, beta1, beta2, weight_decay, epsilon, amsgrad, maximize,
        &workspaceSize, &executor);
    if (ret != ACL_SUCCESS) {
        std::cout << "aclnnMyApplyAdamWV2GetWorkspaceSize failed. ERROR: " << ret << std::endl;
        // Try to get more error info
        const char* errorMsg = aclGetRecentErrMsg();
        if (errorMsg) {
            std::cout << "Error message: " << errorMsg << std::endl;
        }
        return ret;
    }
    std::cout << "GetWorkspaceSize succeeded, workspaceSize=" << workspaceSize << std::endl;
    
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
