/**
 * This program is free software, you can redistribute it and/or modify it.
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
#include <cmath>
#include <cstdint>
#include <chrono>
#include <cstdio>

#include "acl/acl.h"
#include "aclnnop/aclnn_floor_divide.h"

#define CHECK_RET(cond, return_expr)                        \
    do {                                                    \
        if (!(cond)) {                                      \
            return_expr;                                    \
        }                                                   \
    } while (0)

#define LOG_PRINT(message, ...)                             \
    do {                                                    \
        std::printf(message, ##__VA_ARGS__);                \
    } while (0)

/* =================== 通用工具函数 =================== */

int64_t GetShapeSize(const std::vector<int64_t> &shape)
{
    int64_t size = 1;
    for (auto d : shape) {
        size *= d;
    }
    return size;
}

/**
 * AscendCL 初始化：aclInit + setDevice + createStream
 */
int Init(int32_t deviceId, aclrtStream *stream)
{
    aclError ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);

    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);

    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);

    return ACL_SUCCESS;
}

/**
 * 根据 host 数据创建 device 内存 + aclTensor（ND 连续）
 */
template <typename T>
int CreateAclTensor(const std::vector<T> &hostData,
                    const std::vector<int64_t> &shape,
                    void **deviceAddr,
                    aclDataType dataType,
                    aclTensor **tensor)
{
    auto sizeInBytes = static_cast<size_t>(GetShapeSize(shape)) * sizeof(T);

    aclError ret = aclrtMalloc(deviceAddr, sizeInBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);

    ret = aclrtMemcpy(*deviceAddr, sizeInBytes, hostData.data(), sizeInBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    std::vector<int64_t> strides(shape.size(), 1);
    if (!shape.empty()) {
        for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
            strides[static_cast<size_t>(i)] =
                strides[static_cast<size_t>(i + 1)] * shape[static_cast<size_t>(i + 1)];
        }
    }

    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType,
                              strides.data(), 0,
                              aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(),
                              *deviceAddr);
    CHECK_RET(*tensor != nullptr, LOG_PRINT("aclCreateTensor failed\n"); return ACL_ERROR_INVALID_PARAM);
    return ACL_SUCCESS;
}

/**
 * 仅为输出创建 device 内存 + aclTensor
 */
int CreateOutputTensor(aclDataType dataType,
                       const std::vector<int64_t> &shape,
                       void **deviceAddr,
                       aclTensor **tensor)
{
    auto elemNum = GetShapeSize(shape);
    size_t typeSize;
    switch (dataType) {
        case ACL_FLOAT: typeSize = sizeof(float); break;
        case ACL_INT32: typeSize = sizeof(int32_t); break;
        default: typeSize = sizeof(float); break; // 简单处理
    }
    auto sizeInBytes = static_cast<size_t>(elemNum) * typeSize;

    aclError ret = aclrtMalloc(deviceAddr, sizeInBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc out failed. ERROR: %d\n", ret); return ret);

    std::vector<int64_t> strides(shape.size(), 1);
    if (!shape.empty()) {
        for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
            strides[static_cast<size_t>(i)] =
                strides[static_cast<size_t>(i + 1)] * shape[static_cast<size_t>(i + 1)];
        }
    }

    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType,
                              strides.data(), 0,
                              aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(),
                              *deviceAddr);
    CHECK_RET(*tensor != nullptr, LOG_PRINT("aclCreateTensor(out) failed\n"); return ACL_ERROR_INVALID_PARAM);
    return ACL_SUCCESS;
}

/* =================== 结果检查函数 =================== */

int CheckResultFloat(const char *caseName,
                     void *deviceAddr,
                     const std::vector<int64_t> &shape,
                     const std::vector<float> &expect,
                     double atol = 1e-6)
{
    auto elemNum = GetShapeSize(shape);
    CHECK_RET(static_cast<int64_t>(expect.size()) == elemNum,
              LOG_PRINT("[%s] expect size mismatch\n", caseName); return ACL_ERROR_INVALID_PARAM);

    std::vector<float> result(static_cast<size_t>(elemNum), 0.f);
    auto bytes = static_cast<size_t>(elemNum) * sizeof(float);
    aclError ret = aclrtMemcpy(result.data(), bytes, deviceAddr, bytes, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("[%s] aclrtMemcpy D2H failed. ERROR: %d\n", caseName, ret); return ret);

    bool ok = true;
    for (int64_t i = 0; i < elemNum; ++i) {
        double diff = std::fabs(static_cast<double>(result[static_cast<size_t>(i)]) -
                                static_cast<double>(expect[static_cast<size_t>(i)]));
        if (diff > atol) {
            LOG_PRINT("[%s] mismatch at %ld: got=%f, expect=%f, diff=%f\n",
                      caseName, i, result[static_cast<size_t>(i)],
                      expect[static_cast<size_t>(i)], diff);
            ok = false;
        }
    }

    if (ok) {
        LOG_PRINT("[%s] PASS\n", caseName);
        return ACL_SUCCESS;
    }
    LOG_PRINT("[%s] FAILED\n", caseName);
    return ACL_ERROR_INVALID_PARAM;
}

int CheckResultInt32(const char *caseName,
                     void *deviceAddr,
                     const std::vector<int64_t> &shape,
                     const std::vector<int32_t> &expect)
{
    auto elemNum = GetShapeSize(shape);
    CHECK_RET(static_cast<int64_t>(expect.size()) == elemNum,
              LOG_PRINT("[%s] expect size mismatch\n", caseName); return ACL_ERROR_INVALID_PARAM);

    std::vector<int32_t> result(static_cast<size_t>(elemNum), 0);
    auto bytes = static_cast<size_t>(elemNum) * sizeof(int32_t);
    aclError ret = aclrtMemcpy(result.data(), bytes, deviceAddr, bytes, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("[%s] aclrtMemcpy D2H failed. ERROR: %d\n", caseName, ret); return ret);

    bool ok = true;
    for (int64_t i = 0; i < elemNum; ++i) {
        if (result[static_cast<size_t>(i)] != expect[static_cast<size_t>(i)]) {
            LOG_PRINT("[%s] mismatch at %ld: got=%d, expect=%d\n",
                      caseName, i, result[static_cast<size_t>(i)],
                      expect[static_cast<size_t>(i)]);
            ok = false;
        }
    }
    if (ok) {
        LOG_PRINT("[%s] PASS\n", caseName);
        return ACL_SUCCESS;
    }
    LOG_PRINT("[%s] FAILED\n", caseName);
    return ACL_ERROR_INVALID_PARAM;
}

/* =================== 各种测试用例 =================== */

/**
 * Case 1: float32 张量 / 张量，包含正数 + 负数，验证 floor(x / y)
 */
int RunFloorDivideTensorTensorFloat32Basic(aclrtStream stream)
{
    const char *caseName = "FloorDivide_float32_tensor_tensor_basic";

    std::vector<int64_t> shape = {2, 3};
    int64_t elemNum = GetShapeSize(shape);

    std::vector<float> selfHost = {
        1.0f,  -1.0f,  5.5f,
        -5.5f, 0.0f,   7.0f
    };
    std::vector<float> otherHost = {
        2.0f, 2.0f,  -2.0f,
        -2.0f, 3.0f, -3.0f
    };

    std::vector<float> expect(static_cast<size_t>(elemNum), 0.f);
    for (int64_t i = 0; i < elemNum; ++i) {
        float v = selfHost[static_cast<size_t>(i)] / otherHost[static_cast<size_t>(i)];
        expect[static_cast<size_t>(i)] = std::floor(static_cast<double>(v));
    }

    void *selfDevice = nullptr;
    void *otherDevice = nullptr;
    void *outDevice = nullptr;
    aclTensor *self = nullptr;
    aclTensor *other = nullptr;
    aclTensor *out = nullptr;

    aclError ret = CreateAclTensor(selfHost, shape, &selfDevice, ACL_FLOAT, &self);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(otherHost, shape, &otherDevice, ACL_FLOAT, &other);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateOutputTensor(ACL_FLOAT, shape, &outDevice, &out);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    uint64_t workspaceSize = 0;
    void *workspaceAddr = nullptr;
    aclOpExecutor *executor = nullptr;

    aclnnStatus nnRet =
        aclnnFloorDivideGetWorkspaceSize(self, other, out, &workspaceSize, &executor);
    if (nnRet != 0) {
        const char *errMsg = aclGetRecentErrMsg();
        std::cerr << "[" << caseName << "] GetWorkspaceSize failed, ret="
                  << nnRet << ", msg=" << (errMsg ? errMsg : "null") << std::endl;
        return static_cast<int>(nnRet);
    }

    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS,
                  LOG_PRINT("[%s] aclrtMalloc workspace failed. ERROR: %d\n", caseName, ret); return ret);
    }

    nnRet = aclnnFloorDivide(workspaceAddr, workspaceSize, executor, stream);
    if (nnRet != 0) {
        LOG_PRINT("[%s] aclnnFloorDivide failed. ret=%d\n", caseName, nnRet);
        if (workspaceAddr != nullptr && workspaceSize > 0) {
            (void)aclrtFree(workspaceAddr);
        }
        return static_cast<int>(nnRet);
    }

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("[%s] aclrtSynchronizeStream failed. ERROR: %d\n", caseName, ret); return ret);

    int checkRet = CheckResultFloat(caseName, outDevice, shape, expect);

    aclDestroyTensor(self);
    aclDestroyTensor(other);
    aclDestroyTensor(out);
    aclrtFree(selfDevice);
    aclrtFree(otherDevice);
    aclrtFree(outDevice);
    if (workspaceAddr != nullptr && workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }

    return checkRet;
}

/**
 * Case 2: float32 张量 / 张量广播
 * self shape = [2, 3], other shape = [1, 3]
 */
int RunFloorDivideTensorTensorFloat32Broadcast(aclrtStream stream)
{
    const char *caseName = "FloorDivide_float32_tensor_tensor_broadcast";

    std::vector<int64_t> selfShape = {2, 3};
    std::vector<int64_t> otherShape = {1, 3};
    std::vector<int64_t> outShape = selfShape;

    int64_t outNum = GetShapeSize(outShape);

    std::vector<float> selfHost = {
        1.f, 2.f, 3.f,
        4.f, 5.f, 6.f
    };
    std::vector<float> otherHost = {
        2.f, 3.f, 4.f
    };

    std::vector<float> expect(static_cast<size_t>(outNum), 0.f);
    for (int64_t i = 0; i < outNum; ++i) {
        int64_t col = i % 3;
        float a = selfHost[static_cast<size_t>(i)];
        float b = otherHost[static_cast<size_t>(col)];
        expect[static_cast<size_t>(i)] = std::floor(static_cast<double>(a / b));
    }

    void *selfDevice = nullptr;
    void *otherDevice = nullptr;
    void *outDevice = nullptr;
    aclTensor *self = nullptr;
    aclTensor *other = nullptr;
    aclTensor *out = nullptr;

    aclError ret = CreateAclTensor(selfHost, selfShape, &selfDevice, ACL_FLOAT, &self);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(otherHost, otherShape, &otherDevice, ACL_FLOAT, &other);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateOutputTensor(ACL_FLOAT, outShape, &outDevice, &out);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    uint64_t workspaceSize = 0;
    void *workspaceAddr = nullptr;
    aclOpExecutor *executor = nullptr;

    aclnnStatus nnRet =
        aclnnFloorDivideGetWorkspaceSize(self, other, out, &workspaceSize, &executor);
    if (nnRet != 0) {
        const char *errMsg = aclGetRecentErrMsg();
        std::cerr << "[" << caseName << "] GetWorkspaceSize failed, ret="
                  << nnRet << ", msg=" << (errMsg ? errMsg : "null") << std::endl;
        return static_cast<int>(nnRet);
    }

    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS,
                  LOG_PRINT("[%s] aclrtMalloc workspace failed. ERROR: %d\n", caseName, ret); return ret);
    }

    nnRet = aclnnFloorDivide(workspaceAddr, workspaceSize, executor, stream);
    if (nnRet != 0) {
        LOG_PRINT("[%s] aclnnFloorDivide failed. ret=%d\n", caseName, nnRet);
        if (workspaceAddr != nullptr && workspaceSize > 0) {
            (void)aclrtFree(workspaceAddr);
        }
        return static_cast<int>(nnRet);
    }

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("[%s] aclrtSynchronizeStream failed. ERROR: %d\n", caseName, ret); return ret);

    int checkRet = CheckResultFloat(caseName, outDevice, outShape, expect);

    aclDestroyTensor(self);
    aclDestroyTensor(other);
    aclDestroyTensor(out);
    aclrtFree(selfDevice);
    aclrtFree(otherDevice);
    aclrtFree(outDevice);
    if (workspaceAddr != nullptr && workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }

    return checkRet;
}

/**
 * Case 3: float32 张量 / 标量（FloorDivides）
 * out = floor(self / scalar)
 */
int RunFloorDividesTensorScalarFloat32(aclrtStream stream)
{
    const char *caseName = "FloorDivides_float32_tensor_scalar";

    std::vector<int64_t> shape = {4};
    int64_t elemNum = GetShapeSize(shape);

    std::vector<float> selfHost = {1.0f, 2.5f, -3.0f, 4.2f};
    float scalarValue = 2.0f;
    std::vector<float> expect(static_cast<size_t>(elemNum), 0.f);
    for (int64_t i = 0; i < elemNum; ++i) {
        float v = selfHost[static_cast<size_t>(i)] / scalarValue;
        expect[static_cast<size_t>(i)] = std::floor(static_cast<double>(v));
    }

    void *selfDevice = nullptr;
    void *outDevice = nullptr;
    aclTensor *self = nullptr;
    aclTensor *out = nullptr;

    aclError ret = CreateAclTensor(selfHost, shape, &selfDevice, ACL_FLOAT, &self);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateOutputTensor(ACL_FLOAT, shape, &outDevice, &out);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    aclScalar *otherScalar = aclCreateScalar(&scalarValue, ACL_FLOAT);
    CHECK_RET(otherScalar != nullptr,
              LOG_PRINT("[%s] aclCreateScalar failed\n", caseName); return ACL_ERROR_INVALID_PARAM);

    uint64_t workspaceSize = 0;
    void *workspaceAddr = nullptr;
    aclOpExecutor *executor = nullptr;

    ret = aclnnFloorDividesGetWorkspaceSize(self, otherScalar, out, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("[%s] aclnnFloorDividesGetWorkspaceSize failed. ERROR: %d\n", caseName, ret); return ret);

    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS,
                  LOG_PRINT("[%s] aclrtMalloc workspace failed. ERROR: %d\n", caseName, ret); return ret);
    }

    ret = aclnnFloorDivides(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("[%s] aclnnFloorDivides failed. ERROR: %d\n", caseName, ret); return ret);

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("[%s] aclrtSynchronizeStream failed. ERROR: %d\n", caseName, ret); return ret);

    int checkRet = CheckResultFloat(caseName, outDevice, shape, expect);

    aclDestroyTensor(self);
    aclDestroyTensor(out);
    aclDestroyScalar(otherScalar);
    aclrtFree(selfDevice);
    aclrtFree(outDevice);
    if (workspaceAddr != nullptr && workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }

    return checkRet;
}

/**
 * Case 4: int32 张量 / 张量（正整数）
 * out = floor_div(x, y)，正整数情况下与 C 整除一致
 */
int RunFloorDivideTensorTensorInt32(aclrtStream stream)
{
    const char *caseName = "FloorDivide_int32_tensor_tensor_basic";

    std::vector<int64_t> shape = {2, 3};
    int64_t elemNum = GetShapeSize(shape);

    std::vector<int32_t> selfHost = {
        1, 2, 3,
        4, 5, 6
    };
    std::vector<int32_t> otherHost = {
        2, 2, 2,
        3, 3, 4
    };
    std::vector<int32_t> expect(static_cast<size_t>(elemNum), 0);
    for (int64_t i = 0; i < elemNum; ++i) {
        expect[static_cast<size_t>(i)] =
            selfHost[static_cast<size_t>(i)] / otherHost[static_cast<size_t>(i)];
    }

    void *selfDevice = nullptr;
    void *otherDevice = nullptr;
    void *outDevice = nullptr;
    aclTensor *self = nullptr;
    aclTensor *other = nullptr;
    aclTensor *out = nullptr;

    aclError ret = CreateAclTensor(selfHost, shape, &selfDevice, ACL_INT32, &self);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(otherHost, shape, &otherDevice, ACL_INT32, &other);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateOutputTensor(ACL_INT32, shape, &outDevice, &out);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    uint64_t workspaceSize = 0;
    void *workspaceAddr = nullptr;
    aclOpExecutor *executor = nullptr;

    aclnnStatus nnRet =
        aclnnFloorDivideGetWorkspaceSize(self, other, out, &workspaceSize, &executor);
    if (nnRet != 0) {
        const char *errMsg = aclGetRecentErrMsg();
        std::cerr << "[" << caseName << "] GetWorkspaceSize failed, ret="
                  << nnRet << ", msg=" << (errMsg ? errMsg : "null") << std::endl;
        return static_cast<int>(nnRet);
    }

    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS,
                  LOG_PRINT("[%s] aclrtMalloc workspace failed. ERROR: %d\n", caseName, ret); return ret);
    }

    nnRet = aclnnFloorDivide(workspaceAddr, workspaceSize, executor, stream);
    if (nnRet != 0) {
        LOG_PRINT("[%s] aclnnFloorDivide failed. ret=%d\n", caseName, nnRet);
        if (workspaceAddr != nullptr && workspaceSize > 0) {
            (void)aclrtFree(workspaceAddr);
        }
        return static_cast<int>(nnRet);
    }

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("[%s] aclrtSynchronizeStream failed. ERROR: %d\n", caseName, ret); return ret);

    int checkRet = CheckResultInt32(caseName, outDevice, shape, expect);

    aclDestroyTensor(self);
    aclDestroyTensor(other);
    aclDestroyTensor(out);
    aclrtFree(selfDevice);
    aclrtFree(otherDevice);
    aclrtFree(outDevice);
    if (workspaceAddr != nullptr && workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }

    return checkRet;
}

/**
 * Case 5: float32 高维广播
 * self shape = [2, 2, 3], other shape = [1, 2, 1]
 * other 只在第二维上有不同元素
 */
int RunFloorDivideTensorTensorFloat32HighDimBroadcast(aclrtStream stream)
{
    const char *caseName = "FloorDivide_float32_highdim_broadcast";

    std::vector<int64_t> selfShape = {2, 2, 3};  // N,C,W
    std::vector<int64_t> otherShape = {1, 2, 1};
    std::vector<int64_t> outShape = selfShape;

    int64_t outNum = GetShapeSize(outShape);

    std::vector<float> selfHost(static_cast<size_t>(outNum), 0.f);
    for (int64_t i = 0; i < outNum; ++i) {
        selfHost[static_cast<size_t>(i)] = static_cast<float>(i);
    }

    std::vector<float> otherHost = {2.f, 4.f}; // C=0 ->2, C=1 ->4

    std::vector<float> expect(static_cast<size_t>(outNum), 0.f);

    int64_t dim0 = selfShape[0]; // 2
    int64_t dim1 = selfShape[1]; // 2
    int64_t dim2 = selfShape[2]; // 3
    (void)dim0;

    for (int64_t idx = 0; idx < outNum; ++idx) {
        int64_t c = (idx / dim2) % dim1;  // 对应 C 维
        float a = selfHost[static_cast<size_t>(idx)];
        float b = otherHost[static_cast<size_t>(c)];
        expect[static_cast<size_t>(idx)] = std::floor(static_cast<double>(a / b));
    }

    void *selfDevice = nullptr;
    void *otherDevice = nullptr;
    void *outDevice = nullptr;
    aclTensor *self = nullptr;
    aclTensor *other = nullptr;
    aclTensor *out = nullptr;

    aclError ret = CreateAclTensor(selfHost, selfShape, &selfDevice, ACL_FLOAT, &self);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(otherHost, otherShape, &otherDevice, ACL_FLOAT, &other);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateOutputTensor(ACL_FLOAT, outShape, &outDevice, &out);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    uint64_t workspaceSize = 0;
    void *workspaceAddr = nullptr;
    aclOpExecutor *executor = nullptr;

    aclnnStatus nnRet =
        aclnnFloorDivideGetWorkspaceSize(self, other, out, &workspaceSize, &executor);
    if (nnRet != 0) {
        const char *errMsg = aclGetRecentErrMsg();
        std::cerr << "[" << caseName << "] GetWorkspaceSize failed, ret="
                  << nnRet << ", msg=" << (errMsg ? errMsg : "null") << std::endl;
        return static_cast<int>(nnRet);
    }

    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS,
                  LOG_PRINT("[%s] aclrtMalloc workspace failed. ERROR: %d\n", caseName, ret); return ret);
    }

    nnRet = aclnnFloorDivide(workspaceAddr, workspaceSize, executor, stream);
    if (nnRet != 0) {
        LOG_PRINT("[%s] aclnnFloorDivide failed. ret=%d\n", caseName, nnRet);
        if (workspaceAddr != nullptr && workspaceSize > 0) {
            (void)aclrtFree(workspaceAddr);
        }
        return static_cast<int>(nnRet);
    }

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("[%s] aclrtSynchronizeStream failed. ERROR: %d\n", caseName, ret); return ret);

    int checkRet = CheckResultFloat(caseName, outDevice, outShape, expect);

    aclDestroyTensor(self);
    aclDestroyTensor(other);
    aclDestroyTensor(out);
    aclrtFree(selfDevice);
    aclrtFree(otherDevice);
    aclrtFree(outDevice);
    if (workspaceAddr != nullptr && workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }

    return checkRet;
}

/**
 * Case 6: int32 张量 / 张量广播（正整数）
 * self shape = [2, 3], other shape = [1, 3]
 */
int RunFloorDivideTensorTensorInt32Broadcast(aclrtStream stream)
{
    const char *caseName = "FloorDivide_int32_tensor_tensor_broadcast";

    std::vector<int64_t> selfShape = {2, 3};
    std::vector<int64_t> otherShape = {1, 3};
    std::vector<int64_t> outShape = selfShape;

    int64_t outNum = GetShapeSize(outShape);

    std::vector<int32_t> selfHost = {
        10, 11, 12,
        13, 14, 15
    };
    std::vector<int32_t> otherHost = {
        2, 3, 4
    };

    std::vector<int32_t> expect(static_cast<size_t>(outNum), 0);
    for (int64_t i = 0; i < outNum; ++i) {
        int64_t col = i % 3;
        int32_t a = selfHost[static_cast<size_t>(i)];
        int32_t b = otherHost[static_cast<size_t>(col)];
        expect[static_cast<size_t>(i)] = a / b; // 正整数，整除与 floor 一致
    }

    void *selfDevice = nullptr;
    void *otherDevice = nullptr;
    void *outDevice = nullptr;
    aclTensor *self = nullptr;
    aclTensor *other = nullptr;
    aclTensor *out = nullptr;

    aclError ret = CreateAclTensor(selfHost, selfShape, &selfDevice, ACL_INT32, &self);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(otherHost, otherShape, &otherDevice, ACL_INT32, &other);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateOutputTensor(ACL_INT32, outShape, &outDevice, &out);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    uint64_t workspaceSize = 0;
    void *workspaceAddr = nullptr;
    aclOpExecutor *executor = nullptr;

    aclnnStatus nnRet =
        aclnnFloorDivideGetWorkspaceSize(self, other, out, &workspaceSize, &executor);
    if (nnRet != 0) {
        const char *errMsg = aclGetRecentErrMsg();
        std::cerr << "[" << caseName << "] GetWorkspaceSize failed, ret="
                  << nnRet << ", msg=" << (errMsg ? errMsg : "null") << std::endl;
        return static_cast<int>(nnRet);
    }

    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS,
                  LOG_PRINT("[%s] aclrtMalloc workspace failed. ERROR: %d\n", caseName, ret); return ret);
    }

    nnRet = aclnnFloorDivide(workspaceAddr, workspaceSize, executor, stream);
    if (nnRet != 0) {
        LOG_PRINT("[%s] aclnnFloorDivide failed. ret=%d\n", caseName, nnRet);
        if (workspaceAddr != nullptr && workspaceSize > 0) {
            (void)aclrtFree(workspaceAddr);
        }
        return static_cast<int>(nnRet);
    }

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("[%s] aclrtSynchronizeStream failed. ERROR: %d\n", caseName, ret); return ret);

    int checkRet = CheckResultInt32(caseName, outDevice, outShape, expect);

    aclDestroyTensor(self);
    aclDestroyTensor(other);
    aclDestroyTensor(out);
    aclrtFree(selfDevice);
    aclrtFree(otherDevice);
    aclrtFree(outDevice);
    if (workspaceAddr != nullptr && workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }

    return checkRet;
}

/* ==========  性能测试函数 ========== */

int RunFloorDividePerf(aclrtStream stream)
{
    const char *caseName = "FloorDivide_perf_float32_large";
    std::vector<int64_t> shape = {1024, 1024};  // 1M 元素
    int64_t elemNum = GetShapeSize(shape);

    int warmup = 10;
    int repeat = 200;

    LOG_PRINT("\n[%s] shape=[%ld, %ld], elemNum=%ld, warmup=%d, repeat=%d\n",
              caseName, shape[0], shape[1], elemNum, warmup, repeat);

    std::vector<float> selfHost(static_cast<size_t>(elemNum));
    std::vector<float> otherHost(static_cast<size_t>(elemNum));
    for (int64_t i = 0; i < elemNum; ++i) {
        selfHost[static_cast<size_t>(i)]  = static_cast<float>((i % 97) + 1);
        otherHost[static_cast<size_t>(i)] = static_cast<float>((i % 13) + 1);
    }

    void *selfDevice = nullptr;
    void *otherDevice = nullptr;
    void *outDevice = nullptr;
    aclTensor *self = nullptr;
    aclTensor *other = nullptr;
    aclTensor *out = nullptr;

    aclError ret = CreateAclTensor(selfHost, shape, &selfDevice, ACL_FLOAT, &self);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("[%s] CreateAclTensor self failed\n", caseName); return ret);
    ret = CreateAclTensor(otherHost, shape, &otherDevice, ACL_FLOAT, &other);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("[%s] CreateAclTensor other failed\n", caseName); return ret);
    ret = CreateOutputTensor(ACL_FLOAT, shape, &outDevice, &out);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("[%s] CreateOutputTensor out failed\n", caseName); return ret);

    auto run_once = [&](const char *tag) -> int {
        uint64_t workspaceSize = 0;
        void *workspaceAddr = nullptr;
        aclOpExecutor *executor = nullptr;

        aclnnStatus nnRet =
            aclnnFloorDivideGetWorkspaceSize(self, other, out, &workspaceSize, &executor);
        if (nnRet != 0) {
            const char *errMsg = aclGetRecentErrMsg();
            std::cerr << "[" << caseName << "][" << tag << "] GetWorkspaceSize failed, ret="
                      << nnRet << ", msg=" << (errMsg ? errMsg : "null") << std::endl;
            return static_cast<int>(nnRet);
        }

        aclError aclRet = ACL_SUCCESS;
        if (workspaceSize > 0) {
            aclRet = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
            if (aclRet != ACL_SUCCESS) {
                LOG_PRINT("[%s] [%s] aclrtMalloc workspace failed, ret=%d\n", caseName, tag, aclRet);
                return aclRet;
            }
        }

        nnRet = aclnnFloorDivide(workspaceAddr, workspaceSize, executor, stream);
        if (nnRet != 0) {
            LOG_PRINT("[%s] [%s] aclnnFloorDivide failed, ret=%d\n", caseName, tag, nnRet);
            if (workspaceAddr != nullptr && workspaceSize > 0) {
                (void)aclrtFree(workspaceAddr);
            }
            return static_cast<int>(nnRet);
        }

        aclRet = aclrtSynchronizeStream(stream);
        if (aclRet != ACL_SUCCESS) {
            LOG_PRINT("[%s] [%s] aclrtSynchronizeStream failed, ret=%d\n", caseName, tag, aclRet);
            if (workspaceAddr != nullptr && workspaceSize > 0) {
                (void)aclrtFree(workspaceAddr);
            }
            return aclRet;
        }

        if (workspaceAddr != nullptr && workspaceSize > 0) {
            (void)aclrtFree(workspaceAddr);
        }
        return ACL_SUCCESS;
    };

    // warmup
    for (int i = 0; i < warmup; ++i) {
        int r = run_once("warmup");
        CHECK_RET(r == ACL_SUCCESS, return r);
    }

    // timing
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < repeat; ++i) {
        int r = run_once("loop");
        CHECK_RET(r == ACL_SUCCESS, return r);
    }
    auto t1 = std::chrono::high_resolution_clock::now();

    double totalUs = std::chrono::duration<double, std::micro>(t1 - t0).count();
    double avgUs = totalUs / static_cast<double>(repeat);
    double avgMs = avgUs / 1000.0;

    LOG_PRINT("[%s] Total time: %.3f ms for %d runs, avg: %.3f ms (%.3f us)\n",
              caseName, totalUs / 1000.0, repeat, avgMs, avgUs);

    // D2H + 精度对比
    std::vector<float> outHost(static_cast<size_t>(elemNum), 0.f);
    size_t bytes = static_cast<size_t>(elemNum) * sizeof(float);
    ret = aclrtMemcpy(outHost.data(), bytes, outDevice, bytes, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("[%s] aclrtMemcpy D2H failed, ret=%d\n", caseName, ret); return ret);

    double maxDiff = 0.0;
    int64_t maxIdx = -1;
    for (int64_t i = 0; i < elemNum; ++i) {
        double ref = std::floor(static_cast<double>(selfHost[static_cast<size_t>(i)]) /
                                static_cast<double>(otherHost[static_cast<size_t>(i)]));
        double outv = static_cast<double>(outHost[static_cast<size_t>(i)]);
        double diff = std::fabs(outv - ref);
        if (diff > maxDiff) {
            maxDiff = diff;
            maxIdx = i;
        }
    }
    LOG_PRINT("[%s] Max abs diff (ACLNN vs CPU floor(x/y)) = %.8f at index %ld\n",
              caseName, maxDiff, maxIdx);

    LOG_PRINT("[%s] Sample outputs (idx: x, y, nn, ref, diff):\n", caseName);
    for (int i = 0; i < 8 && i < elemNum; ++i) {
        double ref = std::floor(static_cast<double>(selfHost[static_cast<size_t>(i)]) /
                                static_cast<double>(otherHost[static_cast<size_t>(i)]));
        double outv = static_cast<double>(outHost[static_cast<size_t>(i)]);
        double diff = std::fabs(outv - ref);
        LOG_PRINT("  [%d]: %.1f / %.1f -> NN=%.1f, REF=%.1f, diff=%.8f\n",
                  i,
                  selfHost[static_cast<size_t>(i)],
                  otherHost[static_cast<size_t>(i)],
                  outv, ref, diff);
    }

    aclDestroyTensor(self);
    aclDestroyTensor(other);
    aclDestroyTensor(out);
    aclrtFree(selfDevice);
    aclrtFree(otherDevice);
    aclrtFree(outDevice);

    return ACL_SUCCESS;
}

/* =================== main =================== */

int main()
{
    int32_t deviceId = 0;
    aclrtStream stream = nullptr;
    aclError ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    int rc = 0;
    rc |= RunFloorDivideTensorTensorFloat32Basic(stream);
    rc |= RunFloorDivideTensorTensorFloat32Broadcast(stream);
    rc |= RunFloorDividesTensorScalarFloat32(stream);
    rc |= RunFloorDivideTensorTensorInt32(stream);
    rc |= RunFloorDivideTensorTensorFloat32HighDimBroadcast(stream);
    rc |= RunFloorDivideTensorTensorInt32Broadcast(stream);

    int perfRet = RunFloorDividePerf(stream);
    if (perfRet != ACL_SUCCESS) {
        LOG_PRINT("FloorDivide perf test FAILED, ret = %d\n", perfRet);
    }

    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    if (rc == 0) {
        LOG_PRINT("All aclnn_floor_div examples PASS\n");
    } else {
        LOG_PRINT("Some aclnn_floor_div examples FAILED, rc = %d\n", rc);
    }

    return rc;
}
