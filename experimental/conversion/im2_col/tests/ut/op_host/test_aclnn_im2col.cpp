/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2025 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Qiu Zhuang <@qiu-zhuang>
 * - Su Tonghua <@sutonghua>
 *
 * This program is free software: you can redistribute it and/or modify it.
 * Licensed under the CANN Open Software License Agreement Version 2.0 (the "License").
 * You may not use this file except in compliance with the License.
 * See the LICENSE file at the root of the repository for the full text of the License.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTIES OF ANY KIND, EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

#include <gtest/gtest.h>
#include <memory>
#include <vector>
#include <cmath>
#include "acl/acl.h"
#include "aclnnop/aclnn_im2col.h"

class Im2ColHostTest : public testing::Test {
protected:
    void SetUp() override {
        // 初始化 ACL
        aclError ret = aclInit(nullptr);
        ASSERT_EQ(ret, ACL_SUCCESS) << "aclInit failed";

        // 设置设备
        ret = aclrtSetDevice(deviceId_);
        ASSERT_EQ(ret, ACL_SUCCESS) << "aclrtSetDevice failed";

        // 创建 stream
        ret = aclrtCreateStream(&stream_);
        ASSERT_EQ(ret, ACL_SUCCESS) << "aclrtCreateStream failed";
    }

    void TearDown() override {
        // 清理资源
        if (stream_ != nullptr) {
            aclrtDestroyStream(stream_);
        }
        aclrtResetDevice(deviceId_);
        aclFinalize();
    }

    // 辅助函数：创建 aclTensor
    template<typename T>
    aclTensor* CreateAclTensor(const std::vector<T>& hostData, 
                               const std::vector<int64_t>& shape,
                               aclDataType dataType,
                               void** deviceAddr) {
        size_t dataSize = hostData.size() * sizeof(T);
        
        // 申请 device 内存
        aclError ret = aclrtMalloc(deviceAddr, dataSize, ACL_MEM_MALLOC_HUGE_FIRST);
        EXPECT_EQ(ret, ACL_SUCCESS) << "aclrtMalloc failed";
        
        // 拷贝数据到 device
        ret = aclrtMemcpy(*deviceAddr, dataSize, hostData.data(), dataSize, ACL_MEMCPY_HOST_TO_DEVICE);
        EXPECT_EQ(ret, ACL_SUCCESS) << "aclrtMemcpy failed";
        
        // 计算 strides
        std::vector<int64_t> strides(shape.size(), 1);
        for (int64_t i = shape.size() - 2; i >= 0; i--) {
            strides[i] = shape[i + 1] * strides[i + 1];
        }
        
        // 创建 tensor
        aclTensor* tensor = aclCreateTensor(
            shape.data(), shape.size(), dataType, 
            strides.data(), 0, aclFormat::ACL_FORMAT_ND,
            shape.data(), shape.size(), *deviceAddr);
        
        EXPECT_NE(tensor, nullptr) << "aclCreateTensor failed";
        return tensor;
    }

    // 辅助函数：从 device 读取数据
    template<typename T>
    std::vector<T> GetTensorData(void* deviceAddr, size_t size) {
        std::vector<T> hostData(size);
        aclError ret = aclrtMemcpy(
            hostData.data(), size * sizeof(T),
            deviceAddr, size * sizeof(T),
            ACL_MEMCPY_DEVICE_TO_HOST);
        EXPECT_EQ(ret, ACL_SUCCESS) << "aclrtMemcpy D2H failed";
        return hostData;
    }

    // 辅助函数：比较浮点数
    bool FloatEqual(float a, float b, float epsilon = 1e-5) {
        return std::fabs(a - b) < epsilon;
    }

    int32_t deviceId_ = 0;
    aclrtStream stream_ = nullptr;
};

// 测试用例1：基本功能测试 - 3维输入
TEST_F(Im2ColHostTest, BasicTest3D) {
    std::cout << "\n=== Test Case 1: Basic 3D Input ===" << std::endl;
    
    // 输入: [C, H, W] = [2, 3, 3]
    std::vector<int64_t> inputShape = {2, 3, 3};
    std::vector<float> inputData = {
        // Channel 0
        0.0f, 1.0f, 2.0f,
        3.0f, 4.0f, 5.0f,
        6.0f, 7.0f, 8.0f,
        // Channel 1
        9.0f, 10.0f, 11.0f,
        12.0f, 13.0f, 14.0f,
        15.0f, 16.0f, 17.0f
    };
    
    // 参数
    std::vector<int64_t> kernelSize = {2, 2};
    std::vector<int64_t> dilation = {1, 1};
    std::vector<int64_t> padding = {0, 0};
    std::vector<int64_t> stride = {1, 1};
    
    // 输出: [C*kh*kw, L] = [8, 4]
    std::vector<int64_t> outputShape = {8, 4};
    std::vector<float> outputData(32, 0.0f);
    
    // 创建输入 tensor
    void* inputDeviceAddr = nullptr;
    aclTensor* input = CreateAclTensor(inputData, inputShape, ACL_FLOAT, &inputDeviceAddr);
    
    // 创建输出 tensor
    void* outputDeviceAddr = nullptr;
    aclTensor* output = CreateAclTensor(outputData, outputShape, ACL_FLOAT, &outputDeviceAddr);
    
    // 创建参数
    aclIntArray* kernelSizeArray = aclCreateIntArray(kernelSize.data(), kernelSize.size());
    aclIntArray* dilationArray = aclCreateIntArray(dilation.data(), dilation.size());
    aclIntArray* paddingArray = aclCreateIntArray(padding.data(), padding.size());
    aclIntArray* strideArray = aclCreateIntArray(stride.data(), stride.size());
    
    ASSERT_NE(kernelSizeArray, nullptr);
    ASSERT_NE(dilationArray, nullptr);
    ASSERT_NE(paddingArray, nullptr);
    ASSERT_NE(strideArray, nullptr);
    
    // 调用算子
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    
    aclnnStatus ret = aclnnIm2colGetWorkspaceSize(
        input, kernelSizeArray, dilationArray, paddingArray, strideArray,
        output, &workspaceSize, &executor);
    ASSERT_EQ(ret, ACL_SUCCESS) << "aclnnIm2colGetWorkspaceSize failed";
    
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        aclError aclRet = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        ASSERT_EQ(aclRet, ACL_SUCCESS) << "aclrtMalloc for workspace failed";
    }
    
    ret = aclnnIm2col(workspaceAddr, workspaceSize, executor, stream_);
    ASSERT_EQ(ret, ACL_SUCCESS) << "aclnnIm2col failed";
    
    aclError aclRet = aclrtSynchronizeStream(stream_);
    ASSERT_EQ(aclRet, ACL_SUCCESS) << "aclrtSynchronizeStream failed";
    
    // 获取结果
    auto result = GetTensorData<float>(outputDeviceAddr, 32);
    
    // 验证结果（部分关键值）
    std::cout << "Output shape: [8, 4]" << std::endl;
    std::cout << "First 10 values: ";
    for (int i = 0; i < 10; i++) {
        std::cout << result[i] << " ";
    }
    std::cout << std::endl;
    
    // 清理资源
    aclDestroyTensor(input);
    aclDestroyTensor(output);
    aclDestroyIntArray(kernelSizeArray);
    aclDestroyIntArray(dilationArray);
    aclDestroyIntArray(paddingArray);
    aclDestroyIntArray(strideArray);
    aclrtFree(inputDeviceAddr);
    aclrtFree(outputDeviceAddr);
    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }
}

// 测试用例2：4维输入测试
TEST_F(Im2ColHostTest, BasicTest4D) {
    std::cout << "\n=== Test Case 2: Basic 4D Input ===" << std::endl;
    
    // 输入: [N, C, H, W] = [1, 3, 4, 4]
    std::vector<int64_t> inputShape = {1, 3, 4, 4};
    std::vector<float> inputData(48);
    
    // 初始化数据: i % 10
    for (size_t i = 0; i < inputData.size(); i++) {
        inputData[i] = static_cast<float>(i % 10);
    }
    
    // 参数
    std::vector<int64_t> kernelSize = {2, 2};
    std::vector<int64_t> dilation = {1, 1};
    std::vector<int64_t> padding = {0, 0};
    std::vector<int64_t> stride = {1, 1};
    
    // 输出: [N, C*kh*kw, L] = [1, 12, 9]
    std::vector<int64_t> outputShape = {1, 12, 9};
    std::vector<float> outputData(108, 0.0f);
    
    // 创建输入 tensor
    void* inputDeviceAddr = nullptr;
    aclTensor* input = CreateAclTensor(inputData, inputShape, ACL_FLOAT, &inputDeviceAddr);
    
    // 创建输出 tensor
    void* outputDeviceAddr = nullptr;
    aclTensor* output = CreateAclTensor(outputData, outputShape, ACL_FLOAT, &outputDeviceAddr);
    
    // 创建参数
    aclIntArray* kernelSizeArray = aclCreateIntArray(kernelSize.data(), kernelSize.size());
    aclIntArray* dilationArray = aclCreateIntArray(dilation.data(), dilation.size());
    aclIntArray* paddingArray = aclCreateIntArray(padding.data(), padding.size());
    aclIntArray* strideArray = aclCreateIntArray(stride.data(), stride.size());
    
    // 调用算子
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    
    aclnnStatus ret = aclnnIm2colGetWorkspaceSize(
        input, kernelSizeArray, dilationArray, paddingArray, strideArray,
        output, &workspaceSize, &executor);
    ASSERT_EQ(ret, ACL_SUCCESS);
    
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    }
    
    ret = aclnnIm2col(workspaceAddr, workspaceSize, executor, stream_);
    ASSERT_EQ(ret, ACL_SUCCESS);
    
    aclrtSynchronizeStream(stream_);
    
    // 获取结果
    auto result = GetTensorData<float>(outputDeviceAddr, 108);
    
    // 验证前几个值
    std::cout << "Output shape: [1, 12, 9]" << std::endl;
    std::cout << "First 20 values: ";
    for (int i = 0; i < 20; i++) {
        std::cout << result[i] << " ";
    }
    std::cout << std::endl;
    
    // 验证特定位置的值
    EXPECT_TRUE(FloatEqual(result[0], 0.0f));
    EXPECT_TRUE(FloatEqual(result[1], 1.0f));
    EXPECT_TRUE(FloatEqual(result[2], 2.0f));
    
    // 清理资源
    aclDestroyTensor(input);
    aclDestroyTensor(output);
    aclDestroyIntArray(kernelSizeArray);
    aclDestroyIntArray(dilationArray);
    aclDestroyIntArray(paddingArray);
    aclDestroyIntArray(strideArray);
    aclrtFree(inputDeviceAddr);
    aclrtFree(outputDeviceAddr);
    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }
}

// 测试用例3：不同 stride 测试
TEST_F(Im2ColHostTest, DifferentStride) {
    std::cout << "\n=== Test Case 3: Different Stride ===" << std::endl;
    
    // 输入: [2, 4, 4]
    std::vector<int64_t> inputShape = {2, 4, 4};
    std::vector<float> inputData(32);
    for (size_t i = 0; i < inputData.size(); i++) {
        inputData[i] = static_cast<float>(i);
    }
    
    // stride = 2
    std::vector<int64_t> kernelSize = {2, 2};
    std::vector<int64_t> dilation = {1, 1};
    std::vector<int64_t> padding = {0, 0};
    std::vector<int64_t> stride = {2, 2};  // stride = 2
    
    // 输出: [8, 4] (out_H = out_W = 2, L = 4)
    std::vector<int64_t> outputShape = {8, 4};
    std::vector<float> outputData(32, 0.0f);
    
    void* inputDeviceAddr = nullptr;
    aclTensor* input = CreateAclTensor(inputData, inputShape, ACL_FLOAT, &inputDeviceAddr);
    
    void* outputDeviceAddr = nullptr;
    aclTensor* output = CreateAclTensor(outputData, outputShape, ACL_FLOAT, &outputDeviceAddr);
    
    aclIntArray* kernelSizeArray = aclCreateIntArray(kernelSize.data(), kernelSize.size());
    aclIntArray* dilationArray = aclCreateIntArray(dilation.data(), dilation.size());
    aclIntArray* paddingArray = aclCreateIntArray(padding.data(), padding.size());
    aclIntArray* strideArray = aclCreateIntArray(stride.data(), stride.size());
    
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    
    aclnnStatus ret = aclnnIm2colGetWorkspaceSize(
        input, kernelSizeArray, dilationArray, paddingArray, strideArray,
        output, &workspaceSize, &executor);
    ASSERT_EQ(ret, ACL_SUCCESS);
    
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    }
    
    ret = aclnnIm2col(workspaceAddr, workspaceSize, executor, stream_);
    ASSERT_EQ(ret, ACL_SUCCESS);
    
    aclrtSynchronizeStream(stream_);
    
    auto result = GetTensorData<float>(outputDeviceAddr, 32);
    
    std::cout << "Stride=2, Output shape: [8, 4]" << std::endl;
    std::cout << "Result: ";
    for (size_t i = 0; i < result.size(); i++) {
        std::cout << result[i] << " ";
    }
    std::cout << std::endl;
    
    // 清理
    aclDestroyTensor(input);
    aclDestroyTensor(output);
    aclDestroyIntArray(kernelSizeArray);
    aclDestroyIntArray(dilationArray);
    aclDestroyIntArray(paddingArray);
    aclDestroyIntArray(strideArray);
    aclrtFree(inputDeviceAddr);
    aclrtFree(outputDeviceAddr);
    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }
}

// 测试用例4：带 padding 测试
TEST_F(Im2ColHostTest, WithPadding) {
    std::cout << "\n=== Test Case 4: With Padding ===" << std::endl;
    
    // 输入: [1, 3, 3]
    std::vector<int64_t> inputShape = {1, 3, 3};
    std::vector<float> inputData = {
        1.0f, 2.0f, 3.0f,
        4.0f, 5.0f, 6.0f,
        7.0f, 8.0f, 9.0f
    };
    
    // padding = 1
    std::vector<int64_t> kernelSize = {2, 2};
    std::vector<int64_t> dilation = {1, 1};
    std::vector<int64_t> padding = {1, 1};  // padding = 1
    std::vector<int64_t> stride = {1, 1};
    
    // 输出: [4, 16] (out_H = out_W = 4, L = 16)
    std::vector<int64_t> outputShape = {4, 16};
    std::vector<float> outputData(64, 0.0f);
    
    void* inputDeviceAddr = nullptr;
    aclTensor* input = CreateAclTensor(inputData, inputShape, ACL_FLOAT, &inputDeviceAddr);
    
    void* outputDeviceAddr = nullptr;
    aclTensor* output = CreateAclTensor(outputData, outputShape, ACL_FLOAT, &outputDeviceAddr);
    
    aclIntArray* kernelSizeArray = aclCreateIntArray(kernelSize.data(), kernelSize.size());
    aclIntArray* dilationArray = aclCreateIntArray(dilation.data(), dilation.size());
    aclIntArray* paddingArray = aclCreateIntArray(padding.data(), padding.size());
    aclIntArray* strideArray = aclCreateIntArray(stride.data(), stride.size());
    
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    
    aclnnStatus ret = aclnnIm2colGetWorkspaceSize(
        input, kernelSizeArray, dilationArray, paddingArray, strideArray,
        output, &workspaceSize, &executor);
    ASSERT_EQ(ret, ACL_SUCCESS);
    
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    }
    
    ret = aclnnIm2col(workspaceAddr, workspaceSize, executor, stream_);
    ASSERT_EQ(ret, ACL_SUCCESS);
    
    aclrtSynchronizeStream(stream_);
    
    auto result = GetTensorData<float>(outputDeviceAddr, 64);
    
    std::cout << "Padding=1, Output shape: [4, 16]" << std::endl;
    std::cout << "First 20 values: ";
    for (int i = 0; i < 20; i++) {
        std::cout << result[i] << " ";
    }
    std::cout << std::endl;
    
    // 清理
    aclDestroyTensor(input);
    aclDestroyTensor(output);
    aclDestroyIntArray(kernelSizeArray);
    aclDestroyIntArray(dilationArray);
    aclDestroyIntArray(paddingArray);
    aclDestroyIntArray(strideArray);
    aclrtFree(inputDeviceAddr);
    aclrtFree(outputDeviceAddr);
    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }
}

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}