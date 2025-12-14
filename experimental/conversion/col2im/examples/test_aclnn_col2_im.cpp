/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnn_col2_im.h"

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

void PrintOutResult(std::vector<int64_t>& shape, void** deviceAddr)
{
    auto size = GetShapeSize(shape);
    std::vector<float> resultData(size, 0);
    auto ret = aclrtMemcpy(
        resultData.data(), resultData.size() * sizeof(resultData[0]), *deviceAddr, size * sizeof(resultData[0]),
        ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return);
    for (int64_t i = 0; i < size; i++) {
        LOG_PRINT("col2im result[%ld] is: %f\n", i, resultData[i]);
    }
}

int Init(int32_t deviceId, aclrtStream* stream)
{
    // 固定写法，初始化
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
    // 2. 申请device侧内存
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    // 3. 调用aclrtMemcpy将host侧数据拷贝到device侧内存上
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
    // 1. 调用acl进行device/stream初始化
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // 2. 构造输入与输出，需要根据API的接口自定义构造
    // Col2Im输入: [N, C*kernel_h*kernel_w, L] 其中 L = out_H * out_W
    // 示例: 对应im2col的输出作为col2im的输入
    
    // 设置参数
    int64_t N = 1;
    int64_t C = 3;
    int64_t H = 4;  // 目标输出高度
    int64_t W = 4;  // 目标输出宽度
    
    // 卷积参数
    std::vector<int64_t> kernelSizeVec = {2, 2};
    int64_t kernel_h = kernelSizeVec[0];
    int64_t kernel_w = kernelSizeVec[1];
    
    std::vector<int64_t> strideVec = {1, 1};
    int64_t stride_val = strideVec[0];
    
    std::vector<int64_t> paddingVec = {0, 0};
    int64_t padding_val = paddingVec[0];
    
    std::vector<int64_t> dilationVec = {1, 1};
    int64_t dilation_val = dilationVec[0];
    
    // 计算输入shape (col格式)
    // out_H = (H + 2*padding - dilation*(kernel_h-1) - 1) / stride + 1
    // out_W = (W + 2*padding - dilation*(kernel_w-1) - 1) / stride + 1
    int64_t out_H = (H + 2 * padding_val - dilation_val * (kernel_h - 1) - 1) / stride_val + 1;
    int64_t out_W = (W + 2 * padding_val - dilation_val * (kernel_w - 1) - 1) / stride_val + 1;
    int64_t input_channels = C * kernel_h * kernel_w;  // C*kH*kW
    int64_t L = out_H * out_W;
    
    LOG_PRINT("=== Col2Im Test Parameters ===\n");
    LOG_PRINT("Target output shape (image): [%ld, %ld, %ld, %ld]\n", N, C, H, W);
    LOG_PRINT("Kernel: %ldx%ld, Stride: %ld, Padding: %ld, Dilation: %ld\n", 
              kernel_h, kernel_w, stride_val, padding_val, dilation_val);
    LOG_PRINT("Input shape (col): [%ld, %ld, %ld] (N, C*kh*kw, L)\n", N, input_channels, L);
    LOG_PRINT("Derived: out_H=%ld, out_W=%ld, L=%ld\n", out_H, out_W, L);

    // 3. 构造输入tensor (col格式数据)
    aclTensor* input = nullptr;
    void* inputDeviceAddr = nullptr;
    std::vector<int64_t> inputShape = {N, input_channels, L};  // [N, C*kH*kW, L]
    int64_t inputSize = GetShapeSize(inputShape);
    std::vector<float> inputHostData(inputSize, 1.0f);
    
    // 为输入数据填充一些测试值
    for (int64_t i = 0; i < inputSize; i++) {
        inputHostData[i] = static_cast<float>(i % 10);
    }
    
    ret = CreateAclTensor(inputHostData, inputShape, &inputDeviceAddr, aclDataType::ACL_FLOAT, &input);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 4. 创建输出尺寸参数 - aclIntArray对象
    // outputSize: [H, W] - 目标输出图像的高度和宽度
    std::vector<int64_t> outputSizeVec = {H, W};
    aclIntArray* outputSize = aclCreateIntArray(outputSizeVec.data(), outputSizeVec.size());
    CHECK_RET(outputSize != nullptr, LOG_PRINT("create outputSize failed\n"); return -1);
    
    // kernelSize: [kernel_h, kernel_w]
    aclIntArray* kernelSize = aclCreateIntArray(kernelSizeVec.data(), kernelSizeVec.size());
    CHECK_RET(kernelSize != nullptr, LOG_PRINT("create kernelSize failed\n"); return -1);
    
    // dilation: [dilation_h, dilation_w]
    aclIntArray* dilation = aclCreateIntArray(dilationVec.data(), dilationVec.size());
    CHECK_RET(dilation != nullptr, LOG_PRINT("create dilation failed\n"); return -1);
    
    // padding: [padding_h, padding_w]
    aclIntArray* padding = aclCreateIntArray(paddingVec.data(), paddingVec.size());
    CHECK_RET(padding != nullptr, LOG_PRINT("create padding failed\n"); return -1);
    
    // stride: [stride_h, stride_w]
    aclIntArray* stride = aclCreateIntArray(strideVec.data(), strideVec.size());
    CHECK_RET(stride != nullptr, LOG_PRINT("create stride failed\n"); return -1);

    // 5. 构造输出tensor (恢复的图像格式)
    aclTensor* out = nullptr;
    void* outDeviceAddr = nullptr;
    std::vector<int64_t> outShape = {N, C, H, W};  // [N, C, H, W]
    int64_t outSize = GetShapeSize(outShape);
    std::vector<float> outHostData(outSize, 0.0f);
    ret = CreateAclTensor(outHostData, outShape, &outDeviceAddr, aclDataType::ACL_FLOAT, &out);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 6. 调用CANN算子库API
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor;

    // 7. 调用aclnnCol2Im第一段接口
    ret = aclnnCol2ImGetWorkspaceSize(
        input, outputSize, kernelSize, dilation, padding, stride, out, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnCol2ImGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

    LOG_PRINT("Workspace size required: %lu bytes\n", workspaceSize);

    // 根据第一段接口计算出的workspaceSize申请device内存
    void* workspaceAddr = nullptr;
    if (workspaceSize > static_cast<uint64_t>(0)) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }

    // 8. 调用aclnnCol2Im第二段接口
    ret = aclnnCol2Im(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnCol2Im failed. ERROR: %d\n", ret); return ret);

    // 9. （固定写法）同步等待任务执行结束
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    // 10. 获取输出的值，将device侧内存上的结果拷贝至host侧
    LOG_PRINT("\n=== Col2Im Output Results ===\n");
    PrintOutResult(outShape, &outDeviceAddr);

    // 11. 释放aclTensor和aclIntArray
    aclDestroyTensor(input);
    aclDestroyTensor(out);
    aclDestroyIntArray(outputSize);
    aclDestroyIntArray(kernelSize);
    aclDestroyIntArray(dilation);
    aclDestroyIntArray(padding);
    aclDestroyIntArray(stride);

    // 12. 释放device资源
    aclrtFree(inputDeviceAddr);
    aclrtFree(outDeviceAddr);
    if (workspaceSize > static_cast<uint64_t>(0)) {
        aclrtFree(workspaceAddr);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);

    // 13. acl去初始化
    aclFinalize();

    LOG_PRINT("\n=== Col2Im execution completed successfully ===\n");

    return 0;
}