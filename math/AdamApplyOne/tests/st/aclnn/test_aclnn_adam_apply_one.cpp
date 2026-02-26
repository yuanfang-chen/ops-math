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
#include <cmath>
#include "acl/acl.h"
#include "aclnn_adam_apply_one.h"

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

void GoldenAdamApplyOneFp32(const std::vector<float>& m, const std::vector<float>& v, const std::vector<float>& grad,
                            std::vector<float>& mOut, std::vector<float>& vOut,
                            float beta1, float beta2, int64_t size)
{
    for (int64_t i = 0; i < size; i++) {
        mOut[i] = m[i] * beta1 + grad[i] * (1.0f - beta1);
        vOut[i] = v[i] * beta2 + grad[i] * grad[i] * (1.0f - beta2);
    }
}

uint16_t FloatToFp16(float val)
{
    uint32_t bits = *reinterpret_cast<uint32_t*>(&val);
    uint16_t sign = (bits >> 31) & 0x1;
    int16_t exp = ((bits >> 23) & 0xFF) - 127 + 15;
    uint16_t mantissa = (bits >> 13) & 0x3FF;
    if (exp <= 0) {
        return sign << 15;
    } else if (exp >= 31) {
        return (sign << 15) | 0x7FFF;
    }
    return (sign << 15) | (exp << 10) | mantissa;
}

float Fp16ToFloat(uint16_t val)
{
    uint32_t sign = (val >> 15) & 0x1;
    uint32_t exp = (val >> 10) & 0x1F;
    uint32_t mantissa = val & 0x3FF;
    if (exp == 0) {
        if (mantissa == 0) {
            uint32_t result = sign << 31;
            return *reinterpret_cast<float*>(&result);
        }
        exp = 1;
        while ((mantissa & 0x400) == 0) {
            mantissa <<= 1;
            exp--;
        }
        mantissa &= 0x3FF;
        exp = 127 - 15 + exp + 1;
    } else if (exp == 31) {
        uint32_t result = (sign << 31) | 0x7F800000;
        return *reinterpret_cast<float*>(&result);
    } else {
        exp = exp - 15 + 127;
    }
    uint32_t result = (sign << 31) | (exp << 23) | (mantissa << 13);
    return *reinterpret_cast<float*>(&result);
}

void GoldenAdamApplyOneFp16(const std::vector<uint16_t>& m, const std::vector<uint16_t>& v, const std::vector<uint16_t>& grad,
                            std::vector<uint16_t>& mOut, std::vector<uint16_t>& vOut,
                            float beta1, float beta2, int64_t size)
{
    for (int64_t i = 0; i < size; i++) {
        float mFp32 = Fp16ToFloat(m[i]);
        float vFp32 = Fp16ToFloat(v[i]);
        float gradFp32 = Fp16ToFloat(grad[i]);
        float mOutFp32 = mFp32 * beta1 + gradFp32 * (1.0f - beta1);
        float vOutFp32 = vFp32 * beta2 + gradFp32 * gradFp32 * (1.0f - beta2);
        mOut[i] = FloatToFp16(mOutFp32);
        vOut[i] = FloatToFp16(vOutFp32);
    }
}

bool CompareResultFp32(const std::vector<float>& output, const std::vector<float>& golden, int64_t size, double threshold)
{
    bool success = true;
    int diffCount = 0;
    for (int64_t i = 0; i < size; i++) {
        double diff = std::abs(static_cast<double>(output[i]) - static_cast<double>(golden[i]));
        double goldenAbs = std::abs(static_cast<double>(golden[i]));
        double relativeDiff = goldenAbs > 1e-6 ? diff / goldenAbs : diff;
        if (relativeDiff > threshold) {
            if (diffCount < 20) {
                LOG_PRINT("Compare failed at index %ld: output=%f, golden=%f, diff=%f, relativeDiff=%f\n",
                          i, static_cast<double>(output[i]), static_cast<double>(golden[i]), diff, relativeDiff);
            }
            diffCount++;
            success = false;
        }
    }
    if (!success) {
        LOG_PRINT("Total diff count: %d / %ld\n", diffCount, size);
    }
    return success;
}

bool CompareResultFp16(const std::vector<uint16_t>& output, const std::vector<uint16_t>& golden, int64_t size, double threshold)
{
    bool success = true;
    int diffCount = 0;
    for (int64_t i = 0; i < size; i++) {
        float outputFp32 = Fp16ToFloat(output[i]);
        float goldenFp32 = Fp16ToFloat(golden[i]);
        double diff = std::abs(static_cast<double>(outputFp32) - static_cast<double>(goldenFp32));
        double goldenAbs = std::abs(static_cast<double>(goldenFp32));
        double relativeDiff = goldenAbs > 1e-3 ? diff / goldenAbs : diff;
        if (relativeDiff > threshold) {
            if (diffCount < 20) {
                LOG_PRINT("Compare failed at index %ld: output=%f, golden=%f, diff=%f, relativeDiff=%f\n",
                          i, static_cast<double>(outputFp32), static_cast<double>(goldenFp32), diff, relativeDiff);
            }
            diffCount++;
            success = false;
        }
    }
    if (!success) {
        LOG_PRINT("Total diff count: %d / %ld\n", diffCount, size);
    }
    return success;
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

int CreateAclTensorFp32(
    const std::vector<float>& hostData, const std::vector<int64_t>& shape, void** deviceAddr, aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(float);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    *tensor = aclCreateTensor(
        shape.data(), shape.size(), ACL_FLOAT, strides.data(), 0, aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(),
        *deviceAddr);
    return 0;
}

int CreateAclTensorFp16(
    const std::vector<uint16_t>& hostData, const std::vector<int64_t>& shape, void** deviceAddr, aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(uint16_t);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    *tensor = aclCreateTensor(
        shape.data(), shape.size(), ACL_FLOAT16, strides.data(), 0, aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(),
        *deviceAddr);
    return 0;
}

int CreateAclTensorEmptyFp32(
    const std::vector<int64_t>& shape, void** deviceAddr, aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(float);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    *tensor = aclCreateTensor(
        shape.data(), shape.size(), ACL_FLOAT, strides.data(), 0, aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(),
        *deviceAddr);
    return 0;
}

int CreateAclTensorEmptyFp16(
    const std::vector<int64_t>& shape, void** deviceAddr, aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(uint16_t);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    *tensor = aclCreateTensor(
        shape.data(), shape.size(), ACL_FLOAT16, strides.data(), 0, aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(),
        *deviceAddr);
    return 0;
}

int RunAdamApplyOneTestFp32(
    const std::vector<int64_t>& shape, float beta1, float beta2, double threshold)
{
    int64_t size = GetShapeSize(shape);

    std::vector<float> mHostData(size);
    std::vector<float> vHostData(size);
    std::vector<float> gradHostData(size);
    for (int64_t i = 0; i < size; i++) {
        mHostData[i] = static_cast<float>(i % 10) * 0.1f;
        vHostData[i] = static_cast<float>(i % 5) * 0.2f;
        gradHostData[i] = static_cast<float>((i % 7) - 3) * 0.05f;
    }

    std::vector<float> mGoldenData(size);
    std::vector<float> vGoldenData(size);
    GoldenAdamApplyOneFp32(mHostData, vHostData, gradHostData, mGoldenData, vGoldenData, beta1, beta2, size);

    aclTensor* mTensor = nullptr;
    void* mDeviceAddr = nullptr;
    auto ret = CreateAclTensorFp32(mHostData, shape, &mDeviceAddr, &mTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    aclTensor* vTensor = nullptr;
    void* vDeviceAddr = nullptr;
    ret = CreateAclTensorFp32(vHostData, shape, &vDeviceAddr, &vTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    aclTensor* gradTensor = nullptr;
    void* gradDeviceAddr = nullptr;
    ret = CreateAclTensorFp32(gradHostData, shape, &gradDeviceAddr, &gradTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    aclTensor* mOutTensor = nullptr;
    void* mOutDeviceAddr = nullptr;
    ret = CreateAclTensorEmptyFp32(shape, &mOutDeviceAddr, &mOutTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    aclTensor* vOutTensor = nullptr;
    void* vOutDeviceAddr = nullptr;
    ret = CreateAclTensorEmptyFp32(shape, &vOutDeviceAddr, &vOutTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    aclScalar* beta1Scalar = aclCreateScalar(&beta1, aclDataType::ACL_FLOAT);
    CHECK_RET(beta1Scalar != nullptr, LOG_PRINT("aclCreateScalar beta1 failed\n"); return -1);

    aclScalar* beta2Scalar = aclCreateScalar(&beta2, aclDataType::ACL_FLOAT);
    CHECK_RET(beta2Scalar != nullptr, LOG_PRINT("aclCreateScalar beta2 failed\n"); return -1);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor;
    ret = aclnnAdamApplyOneGetWorkspaceSize(
        mTensor, vTensor, gradTensor, beta1Scalar, beta2Scalar,
        mOutTensor, vOutTensor, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnAdamApplyOneGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

    aclrtStream stream;
    int32_t deviceId = 0;
    ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    void* workspaceAddr = nullptr;
    if (workspaceSize > static_cast<uint64_t>(0)) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }

    ret = aclnnAdamApplyOne(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnAdamApplyOne failed. ERROR: %d\n", ret); return ret);

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    std::vector<float> mOutHostData(size);
    std::vector<float> vOutHostData(size);
    ret = aclrtMemcpy(mOutHostData.data(), size * sizeof(float), mOutDeviceAddr, size * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy mOut from device to host failed. ERROR: %d\n", ret); return ret);
    ret = aclrtMemcpy(vOutHostData.data(), size * sizeof(float), vOutDeviceAddr, size * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy vOut from device to host failed. ERROR: %d\n", ret); return ret);

    bool mOutSuccess = CompareResultFp32(mOutHostData, mGoldenData, size, threshold);
    bool vOutSuccess = CompareResultFp32(vOutHostData, vGoldenData, size, threshold);

    if (mOutSuccess && vOutSuccess) {
        LOG_PRINT("Test passed!\n");
    } else {
        LOG_PRINT("Test failed!\n");
    }

    aclDestroyTensor(mTensor);
    aclDestroyTensor(vTensor);
    aclDestroyTensor(gradTensor);
    aclDestroyTensor(mOutTensor);
    aclDestroyTensor(vOutTensor);
    aclDestroyScalar(beta1Scalar);
    aclDestroyScalar(beta2Scalar);
    aclrtFree(mDeviceAddr);
    aclrtFree(vDeviceAddr);
    aclrtFree(gradDeviceAddr);
    aclrtFree(mOutDeviceAddr);
    aclrtFree(vOutDeviceAddr);
    if (workspaceSize > static_cast<uint64_t>(0)) {
        aclrtFree(workspaceAddr);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    return (mOutSuccess && vOutSuccess) ? 0 : -1;
}

int RunAdamApplyOneTestFp16(
    const std::vector<int64_t>& shape, float beta1, float beta2, double threshold)
{
    int64_t size = GetShapeSize(shape);

    std::vector<uint16_t> mHostData(size);
    std::vector<uint16_t> vHostData(size);
    std::vector<uint16_t> gradHostData(size);
    for (int64_t i = 0; i < size; i++) {
        float mVal = static_cast<float>(i % 10) * 0.1f;
        float vVal = static_cast<float>(i % 5) * 0.2f;
        float gradVal = static_cast<float>((i % 7) - 3) * 0.05f;
        mHostData[i] = FloatToFp16(mVal);
        vHostData[i] = FloatToFp16(vVal);
        gradHostData[i] = FloatToFp16(gradVal);
    }

    std::vector<uint16_t> mGoldenData(size);
    std::vector<uint16_t> vGoldenData(size);
    GoldenAdamApplyOneFp16(mHostData, vHostData, gradHostData, mGoldenData, vGoldenData, beta1, beta2, size);

    aclTensor* mTensor = nullptr;
    void* mDeviceAddr = nullptr;
    auto ret = CreateAclTensorFp16(mHostData, shape, &mDeviceAddr, &mTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    aclTensor* vTensor = nullptr;
    void* vDeviceAddr = nullptr;
    ret = CreateAclTensorFp16(vHostData, shape, &vDeviceAddr, &vTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    aclTensor* gradTensor = nullptr;
    void* gradDeviceAddr = nullptr;
    ret = CreateAclTensorFp16(gradHostData, shape, &gradDeviceAddr, &gradTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    aclTensor* mOutTensor = nullptr;
    void* mOutDeviceAddr = nullptr;
    ret = CreateAclTensorEmptyFp16(shape, &mOutDeviceAddr, &mOutTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    aclTensor* vOutTensor = nullptr;
    void* vOutDeviceAddr = nullptr;
    ret = CreateAclTensorEmptyFp16(shape, &vOutDeviceAddr, &vOutTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    aclScalar* beta1Scalar = aclCreateScalar(&beta1, aclDataType::ACL_FLOAT);
    CHECK_RET(beta1Scalar != nullptr, LOG_PRINT("aclCreateScalar beta1 failed\n"); return -1);

    aclScalar* beta2Scalar = aclCreateScalar(&beta2, aclDataType::ACL_FLOAT);
    CHECK_RET(beta2Scalar != nullptr, LOG_PRINT("aclCreateScalar beta2 failed\n"); return -1);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor;
    ret = aclnnAdamApplyOneGetWorkspaceSize(
        mTensor, vTensor, gradTensor, beta1Scalar, beta2Scalar,
        mOutTensor, vOutTensor, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnAdamApplyOneGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

    aclrtStream stream;
    int32_t deviceId = 0;
    ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    void* workspaceAddr = nullptr;
    if (workspaceSize > static_cast<uint64_t>(0)) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }

    ret = aclnnAdamApplyOne(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnAdamApplyOne failed. ERROR: %d\n", ret); return ret);

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    std::vector<uint16_t> mOutHostData(size);
    std::vector<uint16_t> vOutHostData(size);
    ret = aclrtMemcpy(mOutHostData.data(), size * sizeof(uint16_t), mOutDeviceAddr, size * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy mOut from device to host failed. ERROR: %d\n", ret); return ret);
    ret = aclrtMemcpy(vOutHostData.data(), size * sizeof(uint16_t), vOutDeviceAddr, size * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy vOut from device to host failed. ERROR: %d\n", ret); return ret);

    bool mOutSuccess = CompareResultFp16(mOutHostData, mGoldenData, size, threshold);
    bool vOutSuccess = CompareResultFp16(vOutHostData, vGoldenData, size, threshold);

    if (mOutSuccess && vOutSuccess) {
        LOG_PRINT("Test passed!\n");
    } else {
        LOG_PRINT("Test failed!\n");
    }

    aclDestroyTensor(mTensor);
    aclDestroyTensor(vTensor);
    aclDestroyTensor(gradTensor);
    aclDestroyTensor(mOutTensor);
    aclDestroyTensor(vOutTensor);
    aclDestroyScalar(beta1Scalar);
    aclDestroyScalar(beta2Scalar);
    aclrtFree(mDeviceAddr);
    aclrtFree(vDeviceAddr);
    aclrtFree(gradDeviceAddr);
    aclrtFree(mOutDeviceAddr);
    aclrtFree(vOutDeviceAddr);
    if (workspaceSize > static_cast<uint64_t>(0)) {
        aclrtFree(workspaceAddr);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    return (mOutSuccess && vOutSuccess) ? 0 : -1;
}

int main()
{
    int ret = 0;
    float beta1 = 0.9f;
    float beta2 = 0.999f;

    LOG_PRINT("========== Phase 1 ST Test for AdamApplyOne ==========\n");

    LOG_PRINT("\n[Case 1] FP32 1D Shape Test (shape: {128})\n");
    ret |= RunAdamApplyOneTestFp32({128}, beta1, beta2, 0.0001);

    LOG_PRINT("\n[Case 2] FP32 2D Shape Test (shape: {32, 64})\n");
    ret |= RunAdamApplyOneTestFp32({32, 64}, beta1, beta2, 0.0001);

    LOG_PRINT("\n[Case 3] FP32 4D Shape Test (shape: {2, 4, 8, 16})\n");
    ret |= RunAdamApplyOneTestFp32({2, 4, 8, 16}, beta1, beta2, 0.0001);

    LOG_PRINT("\n[Case 4] FP16 1D Shape Test (shape: {128})\n");
    ret |= RunAdamApplyOneTestFp16({128}, beta1, beta2, 0.001);

    LOG_PRINT("\n[Case 5] FP16 2D Shape Test (shape: {32, 64})\n");
    ret |= RunAdamApplyOneTestFp16({32, 64}, beta1, beta2, 0.001);

    LOG_PRINT("\n[Case 6] FP16 4D Shape Test (shape: {2, 4, 8, 16})\n");
    ret |= RunAdamApplyOneTestFp16({2, 4, 8, 16}, beta1, beta2, 0.001);

    LOG_PRINT("\n========== All Tests Completed ==========\n");

    return ret;
}
