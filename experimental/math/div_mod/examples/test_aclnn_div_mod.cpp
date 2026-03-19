/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*
 * 目的：aclnn 调用示例，验证 DivMod 的 q/r 输出。
 * 原因：提供最小运行样例，便于快速冒烟测试。
 * 时间：2026-01-23。
 */

#include <iostream>
#include <vector>
#include <fstream>
#include <string>
#include <cstdlib>
#include <sstream>
#include <algorithm>
#include <cctype>
#include "acl/acl.h"
#include "aclnn_div_mod.h"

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

std::string JoinPath(const std::string& dir, const std::string& fileName)
{
    if (dir.empty()) {
        return fileName;
    }
    if (dir.back() == '/') {
        return dir + fileName;
    }
    return dir + "/" + fileName;
}

template <typename T>
bool ReadBinaryFile(const std::string& path, std::vector<T>& out)
{
    std::ifstream file(path, std::ios::binary);
    if (!file.is_open()) {
        return false;
    }
    file.seekg(0, std::ios::end);
    std::streamsize size = file.tellg();
    file.seekg(0, std::ios::beg);
    if (size <= 0 || size % static_cast<std::streamsize>(sizeof(T)) != 0) {
        return false;
    }
    out.resize(static_cast<size_t>(size / sizeof(T)));
    file.read(reinterpret_cast<char*>(out.data()), size);
    return file.good();
}

template <typename T>
bool WriteBinaryFile(const std::string& path, const std::vector<T>& data)
{
    std::ofstream file(path, std::ios::binary);
    if (!file.is_open()) {
        return false;
    }
    file.write(reinterpret_cast<const char*>(data.data()), data.size() * sizeof(T));
    return file.good();
}

std::string Trim(const std::string& input)
{
    size_t start = 0;
    while (start < input.size() && std::isspace(static_cast<unsigned char>(input[start]))) {
        start++;
    }
    size_t end = input.size();
    while (end > start && std::isspace(static_cast<unsigned char>(input[end - 1]))) {
        end--;
    }
    return input.substr(start, end - start);
}

bool ParseShape(const std::string& value, std::vector<int64_t>& shape)
{
    shape.clear();
    std::stringstream ss(value);
    std::string item;
    while (std::getline(ss, item, ',')) {
        item = Trim(item);
        if (item.empty()) {
            continue;
        }
        shape.push_back(std::stoll(item));
    }
    return !shape.empty();
}

bool ReadCaseMeta(const std::string& caseDir, std::vector<int64_t>& xShape, std::vector<int64_t>& yShape,
    aclDataType& dtype)
{
    auto metaPath = JoinPath(caseDir, "case_meta.txt");
    std::ifstream file(metaPath);
    if (!file.is_open()) {
        return false;
    }
    std::string line;
    std::string dtypeStr = "float16";
    while (std::getline(file, line)) {
        auto pos = line.find('=');
        if (pos == std::string::npos) {
            continue;
        }
        auto key = Trim(line.substr(0, pos));
        auto value = Trim(line.substr(pos + 1));
        if (key == "x_shape") {
            ParseShape(value, xShape);
        } else if (key == "y_shape") {
            ParseShape(value, yShape);
        } else if (key == "dtype") {
            dtypeStr = value;
        }
    }
    if (xShape.empty() || yShape.empty()) {
        return false;
    }
    std::transform(dtypeStr.begin(), dtypeStr.end(), dtypeStr.begin(), ::tolower);
    if (dtypeStr == "float32") {
        dtype = aclDataType::ACL_FLOAT;
    } else {
        dtype = aclDataType::ACL_FLOAT16;
    }
    return true;
}

std::string ResolveCaseDir(const std::string& baseDir, const std::string& caseName)
{
    if (baseDir.empty()) {
        return "";
    }
    auto metaInBase = JoinPath(baseDir, "case_meta.txt");
    if (std::ifstream(metaInBase).is_open()) {
        return baseDir;
    }
    auto caseDir = JoinPath(baseDir, caseName);
    auto metaInCase = JoinPath(caseDir, "case_meta.txt");
    if (std::ifstream(metaInCase).is_open()) {
        return caseDir;
    }
    return "";
}

void PrintOutResult(
    const std::vector<int64_t>& shape, void** qDeviceAddr, void** rDeviceAddr, const std::vector<float>& xHostData,
    const std::vector<float>& yHostData)
{
    auto size = GetShapeSize(shape);
    std::vector<float> qResult(size, 0);
    std::vector<float> rResult(size, 0);
    auto ret = aclrtMemcpy(
        qResult.data(), qResult.size() * sizeof(qResult[0]), *qDeviceAddr, size * sizeof(qResult[0]),
        ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy q result failed. ERROR: %d\n", ret); return);
    ret = aclrtMemcpy(
        rResult.data(), rResult.size() * sizeof(rResult[0]), *rDeviceAddr, size * sizeof(rResult[0]),
        ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy r result failed. ERROR: %d\n", ret); return);

    for (int64_t i = 0; i < size; i++) {
        LOG_PRINT(
            "div_mod x[%ld]=%f, y[%ld]=%f, q[%ld]=%f, r[%ld]=%f\n", i, xHostData[i], i, yHostData[i], i,
            qResult[i], i, rResult[i]);
    }
}

void DumpOutResultFp32(const std::vector<int64_t>& shape, void** qDeviceAddr, void** rDeviceAddr,
    const std::string& outDir)
{
    auto size = GetShapeSize(shape);
    std::vector<float> qResult(size);
    std::vector<float> rResult(size);
    auto ret = aclrtMemcpy(
        qResult.data(), qResult.size() * sizeof(qResult[0]), *qDeviceAddr, size * sizeof(qResult[0]),
        ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy q result failed. ERROR: %d\n", ret); return);
    ret = aclrtMemcpy(
        rResult.data(), rResult.size() * sizeof(rResult[0]), *rDeviceAddr, size * sizeof(rResult[0]),
        ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy r result failed. ERROR: %d\n", ret); return);

    auto qPath = JoinPath(outDir, "output_q.bin");
    auto rPath = JoinPath(outDir, "output_r.bin");
    bool qOk = WriteBinaryFile(qPath, qResult);
    bool rOk = WriteBinaryFile(rPath, rResult);
    CHECK_RET(qOk && rOk, LOG_PRINT("write output bin failed.\n"); return);
    LOG_PRINT("write output_q.bin/output_r.bin to %s\n", outDir.c_str());
}

void DumpOutResultFp16(const std::vector<int64_t>& shape, void** qDeviceAddr, void** rDeviceAddr,
    const std::string& outDir)
{
    auto size = GetShapeSize(shape);
    std::vector<aclFloat16> qResult(size);
    std::vector<aclFloat16> rResult(size);
    auto ret = aclrtMemcpy(
        qResult.data(), qResult.size() * sizeof(qResult[0]), *qDeviceAddr, size * sizeof(qResult[0]),
        ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy q result failed. ERROR: %d\n", ret); return);
    ret = aclrtMemcpy(
        rResult.data(), rResult.size() * sizeof(rResult[0]), *rDeviceAddr, size * sizeof(rResult[0]),
        ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy r result failed. ERROR: %d\n", ret); return);

    auto qPath = JoinPath(outDir, "output_q.bin");
    auto rPath = JoinPath(outDir, "output_r.bin");
    bool qOk = WriteBinaryFile(qPath, qResult);
    bool rOk = WriteBinaryFile(rPath, rResult);
    CHECK_RET(qOk && rOk, LOG_PRINT("write output bin failed.\n"); return);
    LOG_PRINT("write output_q.bin/output_r.bin to %s\n", outDir.c_str());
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
    const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr, aclDataType dataType,
    aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    *tensor = aclCreateTensor(
        shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(),
        *deviceAddr);
    return 0;
}

int main()
{
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    aclTensor* xTensor = nullptr;
    void* xDeviceAddr = nullptr;
    aclTensor* yTensor = nullptr;
    void* yDeviceAddr = nullptr;
    aclTensor* qTensor = nullptr;
    void* qDeviceAddr = nullptr;
    aclTensor* rTensor = nullptr;
    void* rDeviceAddr = nullptr;

    // 如果设置了 DIV_MOD_BIN_DIR，则读取 case 数据并输出 output_q.bin/output_r.bin
    const char* binDirEnv = std::getenv("DIV_MOD_BIN_DIR");
    std::string binDir = (binDirEnv == nullptr) ? "" : std::string(binDirEnv);
    const char* caseEnv = std::getenv("DIV_MOD_CASE");
    std::string caseName = (caseEnv == nullptr) ? "case0_basic_1d" : std::string(caseEnv);
    std::string caseDir = ResolveCaseDir(binDir, caseName);
    std::string xPath = JoinPath(binDir, "input_x.bin");
    std::string yPath = JoinPath(binDir, "input_y.bin");
    std::vector<aclFloat16> xHostDataFp16;
    std::vector<aclFloat16> yHostDataFp16;
    aclDataType binDtype = aclDataType::ACL_FLOAT16;
    std::vector<int64_t> xShape;
    std::vector<int64_t> yShape;
    bool useBin = !caseDir.empty() && ReadCaseMeta(caseDir, xShape, yShape, binDtype);
    if (useBin) {
        xPath = JoinPath(caseDir, "input_x.bin");
        yPath = JoinPath(caseDir, "input_y.bin");
    }

    if (useBin) {
        CHECK_RET(xShape == yShape, LOG_PRINT("DivMod only supports same shape input.\n"); return -1);
        std::vector<int64_t> outShape = xShape;
        auto outSize = static_cast<size_t>(GetShapeSize(outShape));

        if (binDtype == aclDataType::ACL_FLOAT) {
            std::vector<float> xHostDataFp32;
            std::vector<float> yHostDataFp32;
            bool ok = ReadBinaryFile(xPath, xHostDataFp32) && ReadBinaryFile(yPath, yHostDataFp32);
            CHECK_RET(ok, LOG_PRINT("read input bin failed.\n"); return -1);
            CHECK_RET(
                xHostDataFp32.size() == static_cast<size_t>(GetShapeSize(xShape)) &&
                yHostDataFp32.size() == static_cast<size_t>(GetShapeSize(yShape)),
                LOG_PRINT("input bin size not match case_meta shape.\n"); return -1);
            ret = CreateAclTensor(xHostDataFp32, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT, &xTensor);
            CHECK_RET(ret == ACL_SUCCESS, return ret);
            ret = CreateAclTensor(yHostDataFp32, yShape, &yDeviceAddr, aclDataType::ACL_FLOAT, &yTensor);
            CHECK_RET(ret == ACL_SUCCESS, return ret);
            std::vector<float> qHostData(outSize, 0.0f);
            std::vector<float> rHostData(outSize, 0.0f);
            ret = CreateAclTensor(qHostData, outShape, &qDeviceAddr, aclDataType::ACL_FLOAT, &qTensor);
            CHECK_RET(ret == ACL_SUCCESS, return ret);
            ret = CreateAclTensor(rHostData, outShape, &rDeviceAddr, aclDataType::ACL_FLOAT, &rTensor);
            CHECK_RET(ret == ACL_SUCCESS, return ret);
        } else {
            bool ok = ReadBinaryFile(xPath, xHostDataFp16) && ReadBinaryFile(yPath, yHostDataFp16);
            CHECK_RET(ok, LOG_PRINT("read input bin failed.\n"); return -1);
            CHECK_RET(
                xHostDataFp16.size() == static_cast<size_t>(GetShapeSize(xShape)) &&
                yHostDataFp16.size() == static_cast<size_t>(GetShapeSize(yShape)),
                LOG_PRINT("input bin size not match case_meta shape.\n"); return -1);
            std::vector<aclFloat16> qHostData(outSize, static_cast<aclFloat16>(0));
            std::vector<aclFloat16> rHostData(outSize, static_cast<aclFloat16>(0));
            ret = CreateAclTensor(xHostDataFp16, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT16, &xTensor);
            CHECK_RET(ret == ACL_SUCCESS, return ret);
            ret = CreateAclTensor(yHostDataFp16, yShape, &yDeviceAddr, aclDataType::ACL_FLOAT16, &yTensor);
            CHECK_RET(ret == ACL_SUCCESS, return ret);
            ret = CreateAclTensor(qHostData, outShape, &qDeviceAddr, aclDataType::ACL_FLOAT16, &qTensor);
            CHECK_RET(ret == ACL_SUCCESS, return ret);
            ret = CreateAclTensor(rHostData, outShape, &rDeviceAddr, aclDataType::ACL_FLOAT16, &rTensor);
            CHECK_RET(ret == ACL_SUCCESS, return ret);
        }
    } else {
        std::vector<int64_t> xShape = {103}; // 使用非 32 字节对齐的长度测试尾块逻辑
        std::vector<float> xHostData(103, 10.0f);
        for(int i=0; i<103; ++i) xHostData[i] = i + 10.0f; // 构造多样数据
        
        ret = CreateAclTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT, &xTensor);
        CHECK_RET(ret == ACL_SUCCESS, return ret);

        std::vector<int64_t> yShape = {103};
        std::vector<float> yHostData(103, 3.0f);
        ret = CreateAclTensor(yHostData, yShape, &yDeviceAddr, aclDataType::ACL_FLOAT, &yTensor);
        CHECK_RET(ret == ACL_SUCCESS, return ret);

        std::vector<float> qHostData(103, 0);
        ret = CreateAclTensor(qHostData, xShape, &qDeviceAddr, aclDataType::ACL_FLOAT, &qTensor);
        CHECK_RET(ret == ACL_SUCCESS, return ret);

        std::vector<float> rHostData(103, 0);
        ret = CreateAclTensor(rHostData, xShape, &rDeviceAddr, aclDataType::ACL_FLOAT, &rTensor);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
    }

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor;
    ret = aclnnDivModGetWorkspaceSize(xTensor, yTensor, qTensor, rTensor, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnDivModGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

    void* workspaceAddr = nullptr;
    if (workspaceSize > static_cast<uint64_t>(0)) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }

    ret = aclnnDivMod(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnDivMod failed. ERROR: %d\n", ret); return ret);

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    if (useBin) {
        std::vector<int64_t> outShape = xShape;
        if (binDtype == aclDataType::ACL_FLOAT) {
            DumpOutResultFp32(outShape, &qDeviceAddr, &rDeviceAddr, caseDir.empty() ? "." : caseDir);
        } else {
            DumpOutResultFp16(outShape, &qDeviceAddr, &rDeviceAddr, caseDir.empty() ? "." : caseDir);
        }
    } else {
        std::vector<int64_t> xShape = {103};
        std::vector<float> xHostData(103, 10.0f);
        for(int i=0; i<103; ++i) xHostData[i] = i + 10.0f;
        std::vector<float> yHostData(103, 3.0f);
        PrintOutResult(xShape, &qDeviceAddr, &rDeviceAddr, xHostData, yHostData);
    }

    aclDestroyTensor(xTensor);
    aclDestroyTensor(yTensor);
    aclDestroyTensor(qTensor);
    aclDestroyTensor(rTensor);

    aclrtFree(xDeviceAddr);
    aclrtFree(yDeviceAddr);
    aclrtFree(qDeviceAddr);
    aclrtFree(rDeviceAddr);
    if (workspaceSize > static_cast<uint64_t>(0)) {
        aclrtFree(workspaceAddr);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return 0;
}
