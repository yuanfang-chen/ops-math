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
#include <string>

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

std::string ShapeToString(const std::vector<int64_t>& shape)
{
    std::string s = "[";
    for (size_t i = 0; i < shape.size(); i++) {
        s += std::to_string(shape[i]);
        if (i < shape.size() - 1) s += ", ";
    }
    s += "]";
    return s;
}

std::string AxesToString(const std::vector<int64_t>& axes)
{
    std::string s = "[";
    for (size_t i = 0; i < axes.size(); i++) {
        s += std::to_string(axes[i]);
        if (i < axes.size() - 1) s += ", ";
    }
    s += "]";
    return s;
}

// 计算strides
std::vector<int64_t> ComputeStrides(const std::vector<int64_t>& shape)
{
    std::vector<int64_t> strides(shape.size());
    if (shape.empty()) return strides;
    strides[shape.size() - 1] = 1;
    for (int i = shape.size() - 2; i >= 0; i--) {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    return strides;
}

// 将线性索引转换为多维坐标
std::vector<int64_t> LinearToCoord(int64_t linearIdx, const std::vector<int64_t>& shape)
{
    std::vector<int64_t> coord(shape.size());
    auto strides = ComputeStrides(shape);
    for (size_t i = 0; i < shape.size(); i++) {
        coord[i] = linearIdx / strides[i];
        linearIdx %= strides[i];
    }
    return coord;
}

// 将多维坐标转换为线性索引
int64_t CoordToLinear(const std::vector<int64_t>& coord, const std::vector<int64_t>& shape)
{
    auto strides = ComputeStrides(shape);
    int64_t idx = 0;
    for (size_t i = 0; i < coord.size(); i++) {
        idx += coord[i] * strides[i];
    }
    return idx;
}

// CPU端计算ReduceAll的期望结果
std::vector<int8_t> ComputeExpectedReduceAll(
    const std::vector<int8_t>& input,
    const std::vector<int64_t>& inputShape,
    const std::vector<int64_t>& axes,
    const std::vector<int64_t>& outputShape)
{
    int64_t outputSize = GetShapeSize(outputShape);
    std::vector<int8_t> expected(outputSize, 1);  // 初始化为1（True）

    // 规范化axes（处理负数索引）
    std::vector<int64_t> normalizedAxes = axes;
    for (auto& ax : normalizedAxes) {
        if (ax < 0) ax += inputShape.size();
    }

    // 构建非归约维度的索引映射
    std::vector<int64_t> nonReduceDims;
    for (size_t i = 0; i < inputShape.size(); i++) {
        bool isReduceDim = false;
        for (auto ax : normalizedAxes) {
            if (static_cast<int64_t>(i) == ax) {
                isReduceDim = true;
                break;
            }
        }
        if (!isReduceDim) {
            nonReduceDims.push_back(i);
        }
    }

    // 遍历输入的每个元素
    int64_t inputSize = GetShapeSize(inputShape);
    for (int64_t i = 0; i < inputSize; i++) {
        auto inputCoord = LinearToCoord(i, inputShape);

        // 构建输出坐标（只保留非归约维度）
        std::vector<int64_t> outputCoord;
        for (auto dim : nonReduceDims) {
            outputCoord.push_back(inputCoord[dim]);
        }

        // 计算输出索引
        int64_t outputIdx = 0;
        if (!outputCoord.empty()) {
            outputIdx = CoordToLinear(outputCoord, outputShape);
        }

        // 执行逻辑与操作
        expected[outputIdx] = expected[outputIdx] && input[i];
    }

    return expected;
}

struct TestCase {
    std::string name;
    std::string reduceType;
    std::string tileStrategy;
    std::vector<int64_t> xShape;
    std::vector<int64_t> axes;
    std::vector<int64_t> yShape;
    bool keepdim;
};

int RunTestCase(const TestCase& tc, aclrtStream stream, bool& passed)
{
    passed = false;
    int64_t inputSize = GetShapeSize(tc.xShape);
    int64_t outputSize = GetShapeSize(tc.yShape);

    // 生成输入数据：随机分布一些0，让验证更有意义
    std::vector<int8_t> xData(inputSize, 1);
    // 在多个位置放0，确保覆盖不同的归约块
    for (int64_t i = 0; i < inputSize; i++) {
        // 大约10%的元素为0
        if ((i * 7) % 10 == 0) {
            xData[i] = 0;
        }
    }

    std::vector<int8_t> yData(outputSize, 0);

    void* selfAddr = nullptr;
    void* axesAddr = nullptr;
    void* outAddr = nullptr;
    aclTensor* self = nullptr;
    aclTensor* axes = nullptr;
    aclTensor* out = nullptr;

    auto ret = CreateAclTensor(xData, tc.xShape, &selfAddr, aclDataType::ACL_INT8, &self);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 创建 axes tensor (int64类型)
    std::vector<int64_t> axesShape = {static_cast<int64_t>(tc.axes.size())};
    ret = CreateAclTensor(tc.axes, axesShape, &axesAddr, aclDataType::ACL_INT64, &axes);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclTensor(yData, tc.yShape, &outAddr, aclDataType::ACL_INT8, &out);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    ret = aclnnReduceAllGetWorkspaceSize(self, axes, tc.keepdim, out, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("GetWorkspaceSize failed: %d\n", ret); return ret);

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
    }

    ret = aclnnReduceAll(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnReduceAll failed: %d\n", ret); return ret);

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    std::vector<int8_t> resultData(outputSize);
    ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(int8_t), outAddr,
                      resultData.size() * sizeof(int8_t), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // CPU端计算期望结果
    auto expectedData = ComputeExpectedReduceAll(xData, tc.xShape, tc.axes, tc.yShape);

    // 逐元素对比
    int64_t mismatchCount = 0;
    for (int64_t i = 0; i < outputSize; i++) {
        if (resultData[i] != expectedData[i]) {
            mismatchCount++;
        }
    }

    passed = (mismatchCount == 0);

    // 打印结果
    if (passed) {
        LOG_PRINT("  %-25s | %-12s | %-12s | %-18s | %-10s | %-15s | PASS\n",
                  tc.name.c_str(),
                  tc.reduceType.c_str(),
                  tc.tileStrategy.c_str(),
                  ShapeToString(tc.xShape).c_str(),
                  AxesToString(tc.axes).c_str(),
                  ShapeToString(tc.yShape).c_str());
    } else {
        LOG_PRINT("  %-25s | %-12s | %-12s | %-18s | %-10s | %-15s | FAIL (%ld/%ld)\n",
                  tc.name.c_str(),
                  tc.reduceType.c_str(),
                  tc.tileStrategy.c_str(),
                  ShapeToString(tc.xShape).c_str(),
                  AxesToString(tc.axes).c_str(),
                  ShapeToString(tc.yShape).c_str(),
                  mismatchCount, outputSize);
    }

    // 清理
    aclDestroyTensor(self);
    aclDestroyTensor(axes);
    aclDestroyTensor(out);
    aclrtFree(selfAddr);
    aclrtFree(axesAddr);
    aclrtFree(outAddr);
    if (workspaceAddr != nullptr) {
        aclrtFree(workspaceAddr);
    }

    return 0;
}

int main()
{
    LOG_PRINT("========================================\n");
    LOG_PRINT("  ReduceAll 6-Case Combination Test\n");
    LOG_PRINT("========================================\n\n");

    // 初始化
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed: %d\n", ret); return ret);
    ret = aclrtCreateStream(&stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed: %d\n", ret); return ret);

    LOG_PRINT("Device initialized: %d\n\n", deviceId);

    // 定义6种测试用例：ReduceType(3种) × TileStrategy(2种)
    std::vector<TestCase> testCases = {
        // Case 1: CONTIGUOUS + BATCH
        // axes包含最后若干个连续维度，小规模（一次tile处理多个归约）
        {
            "CONTIGUOUS_BATCH",
            "CONTIGUOUS",
            "BATCH",
            {4, 8, 16},    // 输入shape
            {2},           // axes: 最后一维
            {4, 8},        // 输出shape
            false
        },

        // Case 2: CONTIGUOUS + LARGE_SINGLE
        // axes包含最后若干个连续维度，大规模（多次tile处理一个归约）
        {
            "CONTIGUOUS_LARGE",
            "CONTIGUOUS",
            "LARGE_SINGLE",
            {2, 65536},    // 输入shape，归约维度很大
            {1},           // axes: 最后一维
            {2},           // 输出shape
            false
        },

        // Case 3: STRIDED + BATCH
        // axes是中间的连续维度（3D跳步访存），小规模
        {
            "STRIDED_BATCH",
            "STRIDED",
            "BATCH",
            {4, 8, 16},    // 输入shape
            {1},           // axes: 中间维度
            {4, 16},       // 输出shape
            false
        },

        // Case 4: STRIDED + LARGE_SINGLE
        // axes是中间的连续维度，中间维度很大
        {
            "STRIDED_LARGE",
            "STRIDED",
            "LARGE_SINGLE",
            {2, 32768, 4}, // 输入shape，中间维度很大
            {1},           // axes: 中间维度
            {2, 4},        // 输出shape
            false
        },

        // Case 5: ARBITRARY + BATCH
        // axes不连续，小规模
        {
            "ARBITRARY_BATCH",
            "ARBITRARY",
            "BATCH",
            {4, 8, 4, 8},  // 输入shape
            {0, 2},        // axes: 不连续的维度
            {8, 8},        // 输出shape
            false
        },

        // Case 6: ARBITRARY + LARGE_SINGLE
        // axes不连续，归约维度总量大
        {
            "ARBITRARY_LARGE",
            "ARBITRARY",
            "LARGE_SINGLE",
            {128, 4, 128, 4}, // 输入shape
            {0, 2},           // axes: 不连续的维度
            {4, 4},           // 输出shape
            false
        }
    };

    // 打印表头
    LOG_PRINT("  %-25s | %-12s | %-12s | %-18s | %-10s | %-15s | %s\n",
              "TestCase", "ReduceType", "TileStrategy", "InputShape", "Axes", "OutputShape", "Result");
    LOG_PRINT("  %s\n", std::string(120, '-').c_str());

    // 运行所有测试
    int passCount = 0;
    for (const auto& tc : testCases) {
        bool passed = false;
        ret = RunTestCase(tc, stream, passed);
        if (ret != 0) {
            LOG_PRINT("  %-25s | ERROR (code: %d)\n", tc.name.c_str(), ret);
        } else if (passed) {
            passCount++;
        }
    }

    LOG_PRINT("\n========================================\n");
    LOG_PRINT("  Results: %d/%zu tests passed\n", passCount, testCases.size());
    LOG_PRINT("========================================\n");

    // 清理
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    return (passCount == static_cast<int>(testCases.size())) ? 0 : 1;
}
