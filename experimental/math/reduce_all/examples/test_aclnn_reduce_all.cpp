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
#include <set>
#include <chrono>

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

std::string DimsToString(const std::vector<int64_t>& dims)
{
    std::string s = "[";
    for (size_t i = 0; i < dims.size(); i++) {
        s += std::to_string(dims[i]);
        if (i < dims.size() - 1) s += ", ";
    }
    s += "]";
    return s;
}

// 计算strides：根据shape计算每个维度的步长
std::vector<int64_t> ComputeStrides(const std::vector<int64_t>& shape)
{
    if (shape.empty()) return {};
    std::vector<int64_t> strides(shape.size());
    int64_t stride = 1;
    for (int i = static_cast<int>(shape.size()) - 1; i >= 0; --i) {
        strides[i] = stride;
        stride *= shape[i];
    }
    return strides;
}

// 按shape格式打印数据（递归实现）
void PrintTensorRecursive(const std::vector<int8_t>& data, const std::vector<int64_t>& shape,
                          int64_t dim, int64_t offset, const std::vector<int64_t>& strides)
{
    if (dim == static_cast<int64_t>(shape.size()) - 1) {
        // 最内层维度，打印一行数据
        LOG_PRINT("[");
        for (int64_t i = 0; i < shape[dim]; i++) {
            LOG_PRINT("%d", (int)data[offset + i * strides[dim]]);
            if (i < shape[dim] - 1) LOG_PRINT(", ");
        }
        LOG_PRINT("]");
    } else {
        LOG_PRINT("[");
        for (int64_t i = 0; i < shape[dim]; i++) {
            PrintTensorRecursive(data, shape, dim + 1, offset + i * strides[dim], strides);
            if (i < shape[dim] - 1) {
                LOG_PRINT(",\n");
                // 添加缩进
                for (int64_t j = 0; j <= dim; j++) LOG_PRINT(" ");
            }
        }
        LOG_PRINT("]");
    }
}

// 按shape格式打印数据
void PrintTensor(const char* name, const std::vector<int8_t>& data, const std::vector<int64_t>& shape)
{
    LOG_PRINT("  %s %s:\n  ", name, ShapeToString(shape).c_str());
    if (shape.empty()) {
        LOG_PRINT("[%d]", data.empty() ? 0 : (int)data[0]);
    } else {
        std::vector<int64_t> strides = ComputeStrides(shape);
        PrintTensorRecursive(data, shape, 0, 0, strides);
    }
    LOG_PRINT("\n");
}

// 多维坐标转一维偏移：根据多维坐标和步长计算一维内存偏移量
int64_t CoordsToOffset(const std::vector<int64_t>& coords, const std::vector<int64_t>& strides)
{
    int64_t offset = 0;
    for (size_t i = 0; i < coords.size(); ++i) {
        offset += coords[i] * strides[i];
    }
    return offset;
}

// 一维索引转多维坐标：将线性索引转换为多维坐标
std::vector<int64_t> IndexToCoords(int64_t index, const std::vector<int64_t>& shape)
{
    int ndim = static_cast<int>(shape.size());
    std::vector<int64_t> coords(ndim);
    for (int d = ndim - 1; d >= 0; --d) {
        coords[d] = index % shape[d];
        index /= shape[d];
    }
    return coords;
}

// CPU端计算ReduceAll的期望结果
std::vector<int8_t> ComputeExpectedReduceAll(
    const std::vector<int8_t>& input,
    const std::vector<int64_t>& inputShape,
    const std::vector<int64_t>& reduceDims)
{
    int ndim = static_cast<int>(inputShape.size());

    // 规范化dims（处理负数索引）
    std::vector<int64_t> normalizedDims = reduceDims;
    for (auto& ax : normalizedDims) {
        if (ax < 0) ax += ndim;
    }

    // 计算原始数据的完整步长
    std::vector<int64_t> inStrides = ComputeStrides(inputShape);

    // vector 转 set 方便后面 in 判断
    std::set<int64_t> reduceSet(normalizedDims.begin(), normalizedDims.end());

    std::vector<int64_t> keptShape;         // 保留轴的 shape
    std::vector<int64_t> keptStrides;       // 保留轴的 strides

    std::vector<int64_t> reducedShape;      // 聚合轴的 shape
    std::vector<int64_t> reducedStrides;    // 聚合轴的 strides

    // 分离保留轴和聚合轴
    for (int i = 0; i < ndim; ++i) {
        if (reduceSet.count(i)) {
            reducedShape.push_back(inputShape[i]);
            reducedStrides.push_back(inStrides[i]);
        } else {
            keptShape.push_back(inputShape[i]);
            keptStrides.push_back(inStrides[i]);
        }
    }

    // 计算所有输出元素的个数
    int64_t totalOutputElements = 1;
    for (auto s : keptShape) totalOutputElements *= s;

    // 计算每次聚合的元素的个数
    int64_t totalReduceElements = 1;
    for (auto s : reducedShape) totalReduceElements *= s;

    // 初始化输出为1（True）
    std::vector<int8_t> output(totalOutputElements, 1);

    // 外层循环：逐个遍历每个输出的元素，这就是一次聚合
    for (int64_t i = 0; i < totalOutputElements; ++i) {
        // 计算第 i 个输出元素的保留轴坐标
        std::vector<int64_t> keptCoords = IndexToCoords(i, keptShape);

        // 计算 baseOffset：聚合出第 i 个输出元素的那些原始元素的起始地址
        int64_t baseOffset = CoordsToOffset(keptCoords, keptStrides);

        int8_t result = 1;  // 初始化为 True

        // 内层循环：遍历本次聚合的每个元素
        for (int64_t j = 0; j < totalReduceElements; ++j) {
            // 计算聚合轴坐标
            std::vector<int64_t> reducedCoords = IndexToCoords(j, reducedShape);

            // 计算 relativeOffset
            int64_t relativeOffset = CoordsToOffset(reducedCoords, reducedStrides);

            // 使用 baseOffset + relativeOffset 访问原始数据，执行逻辑与操作
            int8_t val = input[baseOffset + relativeOffset];
            result = result && val;
        }

        output[i] = result;
    }

    return output;
}

struct TestCase {
    std::string name;
    std::vector<int64_t> xShape;
    std::vector<int64_t> dims;
    std::vector<int64_t> yShape;
    bool keepdim;
};

struct TestResult {
    bool passed;
    double cpuTimeMs;
    double npuTimeMs;
    double speedup;
};

// NPU预热函数：使用小数据量预热NPU
int WarmupNPU(aclrtStream stream, int warmupCount = 100)
{
    LOG_PRINT("========================================\n");
    LOG_PRINT("  NPU Warmup (%d iterations)\n", warmupCount);
    LOG_PRINT("========================================\n");

    // 使用小数据量进行预热
    std::vector<int64_t> warmupShape = {4, 8};
    std::vector<int64_t> warmupDims = {1};
    std::vector<int64_t> warmupOutShape = {4};
    int64_t inputSize = 32;
    int64_t outputSize = 4;

    std::vector<int8_t> xData(inputSize, 1);
    std::vector<int8_t> yData(outputSize, 0);

    void* selfAddr = nullptr;
    void* outAddr = nullptr;
    aclTensor* self = nullptr;
    aclIntArray* dims = nullptr;
    aclTensor* out = nullptr;

    auto ret = CreateAclTensor(xData, warmupShape, &selfAddr, aclDataType::ACL_INT8, &self);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    dims = aclCreateIntArray(warmupDims.data(), warmupDims.size());
    CHECK_RET(dims != nullptr, LOG_PRINT("aclCreateIntArray failed\n"); return -1);

    ret = CreateAclTensor(yData, warmupOutShape, &outAddr, aclDataType::ACL_INT8, &out);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    LOG_PRINT("  Warming up...\n");
    for (int i = 0; i < warmupCount; i++) {
        uint64_t workspaceSize = 0;
        aclOpExecutor* executor = nullptr;

        ret = aclnnReduceAllGetWorkspaceSize(self, dims, false, out, &workspaceSize, &executor);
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

        if (workspaceAddr != nullptr) {
            aclrtFree(workspaceAddr);
        }

        if ((i + 1) % 20 == 0) {
            LOG_PRINT("  Progress: %d/%d\n", i + 1, warmupCount);
        }
    }

    // 清理
    aclDestroyTensor(self);
    aclDestroyIntArray(dims);
    aclDestroyTensor(out);
    aclrtFree(selfAddr);
    aclrtFree(outAddr);

    LOG_PRINT("  Warmup completed!\n\n");
    return 0;
}

int RunTestCase(const TestCase& tc, aclrtStream stream, TestResult& result)
{
    result.passed = false;
    result.cpuTimeMs = 0.0;
    result.npuTimeMs = 0.0;
    result.speedup = 0.0;

    int64_t inputSize = GetShapeSize(tc.xShape);
    int64_t outputSize = GetShapeSize(tc.yShape);

    LOG_PRINT("\n[%s] Input: %s, Dims: %s, Output: %s\n",
              tc.name.c_str(),
              ShapeToString(tc.xShape).c_str(),
              DimsToString(tc.dims).c_str(),
              ShapeToString(tc.yShape).c_str());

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
    void* outAddr = nullptr;
    aclTensor* self = nullptr;
    aclIntArray* dims = nullptr;  // 改为 aclIntArray
    aclTensor* out = nullptr;

    auto ret = CreateAclTensor(xData, tc.xShape, &selfAddr, aclDataType::ACL_INT8, &self);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 创建 dims aclIntArray（作为属性传入）
    dims = aclCreateIntArray(tc.dims.data(), tc.dims.size());
    CHECK_RET(dims != nullptr, LOG_PRINT("aclCreateIntArray failed\n"); return -1);

    ret = CreateAclTensor(yData, tc.yShape, &outAddr, aclDataType::ACL_INT8, &out);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    ret = aclnnReduceAllGetWorkspaceSize(self, dims, tc.keepdim, out, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("GetWorkspaceSize failed: %d\n", ret); return ret);

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
    }

    // NPU计时开始
    LOG_PRINT("  [NPU] 正在计算...\n");
    auto npuStart = std::chrono::high_resolution_clock::now();

    ret = aclnnReduceAll(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnReduceAll failed: %d\n", ret); return ret);

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // NPU计时结束
    auto npuEnd = std::chrono::high_resolution_clock::now();
    result.npuTimeMs = std::chrono::duration<double, std::milli>(npuEnd - npuStart).count();
    LOG_PRINT("  [NPU] 计算完成, 耗时: %.3f ms\n", result.npuTimeMs);

    std::vector<int8_t> resultData(outputSize);
    ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(int8_t), outAddr,
                      resultData.size() * sizeof(int8_t), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // CPU计时开始
    LOG_PRINT("  [CPU] 正在计算...\n");
    auto cpuStart = std::chrono::high_resolution_clock::now();

    auto expectedData = ComputeExpectedReduceAll(xData, tc.xShape, tc.dims);

    // CPU计时结束
    auto cpuEnd = std::chrono::high_resolution_clock::now();
    result.cpuTimeMs = std::chrono::duration<double, std::milli>(cpuEnd - cpuStart).count();
    LOG_PRINT("  [CPU] 计算完成, 耗时: %.3f ms\n", result.cpuTimeMs);

    // 计算加速比
    if (result.npuTimeMs > 0) {
        result.speedup = result.cpuTimeMs / result.npuTimeMs;
    }
    LOG_PRINT("  加速比 (CPU/NPU): %.2fx\n", result.speedup);

    // 打印调试信息
    LOG_PRINT("\n[%s] dims: %s\n", tc.name.c_str(), DimsToString(tc.dims).c_str());

    // 按shape格式打印输入数据
    // PrintTensor("Input", xData, tc.xShape);

    // 按shape格式打印NPU结果
    PrintTensor("NPU Result", resultData, tc.yShape);

    // 按shape格式打印CPU期望结果
    PrintTensor("Expected", expectedData, tc.yShape);

    // 逐元素对比
    int64_t mismatchCount = 0;
    for (int64_t i = 0; i < outputSize; i++) {
        if (resultData[i] != expectedData[i]) {
            mismatchCount++;
        }
    }

    result.passed = (mismatchCount == 0);

    // 打印结果
    if (result.passed) {
        LOG_PRINT("  Result: PASS\n");
    } else {
        LOG_PRINT("  Result: FAIL (%ld/%ld mismatch)\n", mismatchCount, outputSize);
    }

    // 清理
    aclDestroyTensor(self);
    aclDestroyIntArray(dims);  // 改用 aclDestroyIntArray
    aclDestroyTensor(out);
    aclrtFree(selfAddr);
    aclrtFree(outAddr);
    if (workspaceAddr != nullptr) {
        aclrtFree(workspaceAddr);
    }

    return 0;
}

int main()
{
    LOG_PRINT("========================================\n");
    LOG_PRINT("  ReduceAll Simple Test\n");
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

    // NPU预热
    // ret = WarmupNPU(stream, 100);
    // CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("WarmupNPU failed: %d\n", ret); return ret);

    // 简单测试用例
    std::vector<TestCase> testCases = {
        // {"2D_LastAxis", {4, 30000}, {}, {1}, false},
        {"2D_LastAxis", {4, 3000000}, {0, 1}, {1}, false},
        {"2D_LastAxis", {4, 3000000}, {0, 1}, {1}, false},
        {"2D_LastAxis", {4, 3000000}, {0, 1}, {1}, false},
        {"2D_LastAxis", {4, 3000000}, {0, 1}, {1}, false},
        {"2D_LastAxis", {4, 3000000}, {1}, {4}, false},
        {"3D_MiddleAxis", {4, 30000, 5}, {1}, {4, 5}, false},
        {"3D_LastAxis", {4, 3, 5}, {2}, {4, 3}, false},
        {"4D_MultiDims", {2, 4, 500, 200}, {3}, {2, 4, 500}, false},
        {"4D_MultiDims", {2, 4, 500, 200}, {2, 3}, {2, 5}, false},
        {"4D_MultiDims", {2, 4, 5, 2000}, {1}, {2, 5, 2000}, false},
        {"4D_MultiDims", {2, 400, 5, 2}, {2}, {2, 400, 2}, false},
        {"4D_MultiDims", {2, 4, 5, 200}, {1, 2}, {2,200}, false},
        {"4D_MultiDims", {2, 4, 5, 2}, {0, 2}, {4,2}, false},
        {"4D_MultiDims", {2, 4, 8, 1600000}, {2, 3}, {2, 4}, false},
        {"4D_MultiDims", {200, 4, 8, 1600}, {1}, {200, 8, 1600}, false},
        {"4D_MultiDims", {2, 4, 8, 8}, {1}, {2, 8, 8}, false},
        {"4D_MultiDims", {2, 8, 8, 8}, {1}, {2, 8, 8}, false},
        {"4D_MultiDims", {2, 4, 800000, 16}, {2}, {2, 4, 16}, false},
        {"4D_MultiDims", {2, 4, 8, 160000}, {1, 2}, {2,160000}, false},
        {"4D_MultiDims", {2, 4, 800, 16}, {0, 2}, {4,16}, false},
        {"8D_MultiDims", {2, 4, 8, 3, 8, 28, 18, 26}, {0, 2, 4, 6}, {4,3,28,26}, false},
        // // 全规约
        // {"8D_MultiDims", {2, 4, 8, 3, 8, 28, 18, 26}, {0, 1, 2, 3, 4, 5, 6, 7}, {1}, false},
        // {"8D_MultiDims", {2, 4, 8, 3, 8, 28, 18, 26}, {}, {1}, false},

    };

    // 运行所有测试，保存结果
    std::vector<TestResult> results(testCases.size());
    int passCount = 0;
    for (size_t i = 0; i < testCases.size(); i++) {
        ret = RunTestCase(testCases[i], stream, results[i]);
        if (ret != 0) {
            LOG_PRINT("  ERROR (code: %d)\n", ret);
        }
        if (results[i].passed) passCount++;
    }

    // 打印汇总表格
    LOG_PRINT("\n==========================================================================================================\n");
    LOG_PRINT("  Summary Table\n");
    LOG_PRINT("==========================================================================================================\n");
    LOG_PRINT("  %-15s | %-25s | %-12s | %-15s | %-12s | %-12s | %-10s | %s\n",
              "TestCase", "InputShape", "Dims", "OutputShape", "CPU(ms)", "NPU(ms)", "Speedup", "Result");
    LOG_PRINT("  %s\n", std::string(130, '-').c_str());
    for (size_t i = 0; i < testCases.size(); i++) {
        const auto& tc = testCases[i];
        const auto& res = results[i];
        LOG_PRINT("  %-15s | %-25s | %-12s | %-15s | %-12.3f | %-12.3f | %-10.2fx | %s\n",
                  tc.name.c_str(),
                  ShapeToString(tc.xShape).c_str(),
                  DimsToString(tc.dims).c_str(),
                  ShapeToString(tc.yShape).c_str(),
                  res.cpuTimeMs,
                  res.npuTimeMs,
                  res.speedup,
                  res.passed ? "PASS" : "FAIL");
    }
    LOG_PRINT("  %s\n", std::string(130, '-').c_str());
    LOG_PRINT("  Results: %d/%zu tests passed\n", passCount, testCases.size());
    LOG_PRINT("==========================================================================================================\n");

    

    // 清理
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    return (passCount == static_cast<int>(testCases.size())) ? 0 : 1;
}
