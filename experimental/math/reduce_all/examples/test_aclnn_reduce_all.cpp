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
#include <cstring>

#include "acl/acl.h"
#include "aclnnop/aclnn_reduce_all.h"

#define CHECK_RET(cond, return_expr) \
    do { \
        if (!(cond)) { \
            return_expr; \
        } \
    } while (0)

#define LOG_PRINT(message, ...) \
    do { \
        printf(message, ##__VA_ARGS__); \
    } while (0)

int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t size = 1;
    for (auto dim : shape) {
        size *= dim;
    }
    return size;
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
    const std::vector<T>& hostData,
    const std::vector<int64_t>& shape,
    void** deviceAddr,
    aclDataType dataType,
    aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);

    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);

    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    std::vector<int64_t> strides(shape.size());
    strides[shape.size() - 1] = 1;
    for (int i = shape.size() - 2; i >= 0; i--) {
        strides[i] = strides[i + 1] * shape[i + 1];
    }

    *tensor = aclCreateTensor(
        shape.data(), shape.size(), dataType, strides.data(), 0,
        aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), *deviceAddr);
    return 0;
}

int main()
{
    // 1. 初始化
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // 2. 创建输入数据
    // 输入 x: shape [2, 3]，int8 类型表示布尔值 (1=True, 0=False)
    std::vector<int64_t> xShape = {2, 3};
    std::vector<int8_t> xData = {
        1, 1, 1,  // 第一行全为 True
        1, 0, 1   // 第二行有一个 False
    };

    // axes: 沿最后一维归约
    std::vector<int64_t> axesShape = {1};
    std::vector<int32_t> axesData = {-1};

    // 输出 y: shape [2] (keep_dims=false)
    std::vector<int64_t> yShape = {2};
    std::vector<int8_t> yData(GetShapeSize(yShape), 0);

    // 3. 创建 aclTensor
    void* xAddr = nullptr;
    void* axesAddr = nullptr;
    void* yAddr = nullptr;
    aclTensor* x = nullptr;
    aclTensor* axes = nullptr;
    aclTensor* y = nullptr;

    ret = CreateAclTensor(xData, xShape, &xAddr, aclDataType::ACL_INT8, &x);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclTensor(axesData, axesShape, &axesAddr, aclDataType::ACL_INT32, &axes);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclTensor(yData, yShape, &yAddr, aclDataType::ACL_INT8, &y);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 4. 调用 aclnnReduceAll
    bool keepDims = false;
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    ret = aclnnReduceAllGetWorkspaceSize(x, axes, keepDims, y, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnReduceAllGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc workspace failed. ERROR: %d\n", ret); return ret);
    }

    ret = aclnnReduceAll(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnReduceAll failed. ERROR: %d\n", ret); return ret);

    // 5. 同步等待
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    // 6. 读取结果
    std::vector<int8_t> resultData(GetShapeSize(yShape));
    ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(int8_t), yAddr,
                      resultData.size() * sizeof(int8_t), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy result failed. ERROR: %d\n", ret); return ret);

    // 7. 打印结果
    LOG_PRINT("ReduceAll result:\n");
    LOG_PRINT("Input x (shape [2, 3]):\n");
    for (size_t i = 0; i < xShape[0]; i++) {
        for (size_t j = 0; j < xShape[1]; j++) {
            LOG_PRINT("%d ", static_cast<int>(xData[i * xShape[1] + j]));
        }
        LOG_PRINT("\n");
    }
    LOG_PRINT("\nOutput y (reduce along axis=-1):\n");
    for (size_t i = 0; i < yShape[0]; i++) {
        LOG_PRINT("%d ", static_cast<int>(resultData[i]));
    }
    LOG_PRINT("\n");

    // 预期结果: [1, 0]
    // 第一行: 1 AND 1 AND 1 = 1 (True)
    // 第二行: 1 AND 0 AND 1 = 0 (False)
    LOG_PRINT("\nExpected: [1, 0]\n");

    // 8. 清理资源
    aclDestroyTensor(x);
    aclDestroyTensor(axes);
    aclDestroyTensor(y);
    aclrtFree(xAddr);
    aclrtFree(axesAddr);
    aclrtFree(yAddr);
    if (workspaceAddr != nullptr) {
        aclrtFree(workspaceAddr);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    LOG_PRINT("Test aclnnReduceAll success!\n");
    return 0;
}
