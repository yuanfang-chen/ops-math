/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_aclnn_reduce_sum_without_none.cpp
 * \brief example for reduce_sum_without_none
 */

#include <iostream>
#include <vector>
#include "aclnn_reduce_sum_without_none.h"
#include "aclnn_kernels/cast.h"
#include "common.h"

// 示例1: 基础用法 - 1D 张量
void Example1()
{
    // 1. 创建输入张量 x: (10,), 包含 NaN
    std::vector<float> xHost = {1.0, std::nanf(""), 3.0, 4.0, std::nanf(""),
                                 6.0, 7.0, 8.0, std::nanf(""), 10.0};
    auto xDevice = CreateDeviceTensor(xHost);
    
    // 2. 创建 axes: [0]
    std::vector<int64_t> axesHost = {0};
    auto axesDevice = CreateDeviceTensor(axesHost);
    
    // 3. 创建输出张量 y: ()
    auto yDevice = CreateDeviceTensor<float>({});
    
    // 4. 调用 aclnnReduceSumWithoutNoneGetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    
    auto ret = aclnnReduceSumWithoutNoneGetWorkspaceSize(
        xDevice.get(),
        axesDevice.get(),
        false,  // keep_dims
        yDevice.get(),
        &workspaceSize,
        &executor);
    
    CHECK_RET(ret == ACLNN_SUCCESS, LOG_PRINT("aclnnReduceSumWithoutNoneGetWorkspaceSize failed. ret: %d\n", ret); return);
    
    // 5. 分配 workspace
    auto workspace = CreateWorkspace(workspaceSize);
    
    // 6. 调用 aclnnReduceSumWithoutNone
    ret = aclnnReduceSumWithoutNone(workspace.get(), workspaceSize, executor, nullptr);
    CHECK_RET(ret == ACLNN_SUCCESS, LOG_PRINT("aclnnReduceSumWithoutNone failed. ret: %d\n", ret); return);
    
    // 7. 获取结果
    float result = GetScalarValue<float>(yDevice.get());
    LOG_PRINT("Result: %f (expected: 39.0)\n", result);
}

// 示例2: 2D 张量
void Example2()
{
    // 1. 创建输入张量 x: (3, 4)
    std::vector<float> xHost = {
        1.0, std::nanf(""), 3.0, 4.0,
        5.0, 6.0, std::nanf(""), 8.0,
        9.0, 10.0, 11.0, 12.0
    };
    auto xDevice = CreateDeviceTensor(xHost, {3, 4});
    
    // 2. 创建 axes: [1]
    std::vector<int64_t> axesHost = {1};
    auto axesDevice = CreateDeviceTensor(axesHost);
    
    // 3. 创建输出张量 y: (3,)
    auto yDevice = CreateDeviceTensor<float>({3});
    
    // 4. 调用算子
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    
    auto ret = aclnnReduceSumWithoutNoneGetWorkspaceSize(
        xDevice.get(),
        axesDevice.get(),
        false,  // keep_dims
        yDevice.get(),
        &workspaceSize,
        &executor);
    
    CHECK_RET(ret == ACLNN_SUCCESS, LOG_PRINT("aclnnReduceSumWithoutNoneGetWorkspaceSize failed. ret: %d\n", ret); return);
    
    // 5. 执行
    auto workspace = CreateWorkspace(workspaceSize);
    ret = aclnnReduceSumWithoutNone(workspace.get(), workspaceSize, executor, nullptr);
    CHECK_RET(ret == ACLNN_SUCCESS, LOG_PRINT("aclnnReduceSumWithoutNone failed. ret: %d\n", ret); return);
    
    // 6. 获取结果
    auto result = GetTensorValue<float>(yDevice.get());
    LOG_PRINT("Result: ");
    for (auto val : result) {
        LOG_PRINT("%f ", val);
    }
    LOG_PRINT("(expected: 8.0 19.0 42.0)\n");
}

// 示例3: 空 axes（对所有轴归约）
void Example3()
{
    // 1. 创建输入张量 x: (2, 3)
    std::vector<float> xHost = {
        1.0, std::nanf(""), 3.0,
        4.0, 5.0, std::nanf("")
    };
    auto xDevice = CreateDeviceTensor(xHost, {2, 3});
    
    // 2. 创建空 axes: []
    std::vector<int64_t> axesHost = {};
    auto axesDevice = CreateDeviceTensor(axesHost);
    
    // 3. 创建输出张量 y: ()
    auto yDevice = CreateDeviceTensor<float>({});
    
    // 4. 调用算子
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    
    auto ret = aclnnReduceSumWithoutNoneGetWorkspaceSize(
        xDevice.get(),
        axesDevice.get(),
        false,  // keep_dims
        yDevice.get(),
        &workspaceSize,
        &executor);
    
    CHECK_RET(ret == ACLNN_SUCCESS, LOG_PRINT("aclnnReduceSumWithoutNoneGetWorkspaceSize failed. ret: %d\n", ret); return);
    
    // 5. 执行
    auto workspace = CreateWorkspace(workspaceSize);
    ret = aclnnReduceSumWithoutNone(workspace.get(), workspaceSize, executor, nullptr);
    CHECK_RET(ret == ACLNN_SUCCESS, LOG_PRINT("aclnnReduceSumWithoutNone failed. ret: %d\n", ret); return);
    
    // 6. 获取结果
    float result = GetScalarValue<float>(yDevice.get());
    LOG_PRINT("Result: %f (expected: 13.0)\n", result);
}

int main()
{
    // 初始化 ACL
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ret: %d\n", ret); return -1);
    
    // 设置 device
    ret = aclrtSetDevice(0);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ret: %d\n", ret); aclFinalize(); return -1);
    
    // 创建 context
    aclrtContext context;
    ret = aclrtCreateContext(&context, 0);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateContext failed. ret: %d\n", ret); aclFinalize(); return -1);
    
    // 执行示例
    LOG_PRINT("=== Example 1: 1D tensor ===\n");
    Example1();
    
    LOG_PRINT("\n=== Example 2: 2D tensor ===\n");
    Example2();
    
    LOG_PRINT("\n=== Example 3: Empty axes ===\n");
    Example3();
    
    // 清理
    aclrtDestroyContext(context);
    aclrtResetDevice(0);
    aclFinalize();
    
    return 0;
}
