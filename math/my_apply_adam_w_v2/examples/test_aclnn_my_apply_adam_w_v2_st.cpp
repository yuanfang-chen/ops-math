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
#include <fstream>
#include <vector>
#include <string>
#include <sstream>
#include <algorithm>
#include <cstring>
#include <cmath>
#include <stdio.h>
#include <stdlib.h>
#include "acl/acl.h"
#include "aclnn_my_apply_adam_w_v2.h"

static void setup_buffer() __attribute__((constructor));
static void setup_buffer() {
    setbuf(stdout, NULL);
    setbuf(stderr, NULL);
}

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

std::string NpyArrayToString(const std::vector<int64_t>& shape);

struct NpyArray {
    std::vector<int64_t> shape;
    std::vector<float> data;
    bool isFloat32;
};

class NpyReader {
public:
    static NpyArray read(const std::string& filepath) {
        std::ifstream file(filepath, std::ios::binary);
        if (!file.is_open()) {
            LOG_PRINT("Failed to open file: %s\n", filepath.c_str());
            return NpyArray();
        }

        char magic[6];
        file.read(magic, 6);
        if (std::strncmp(magic, "\x93NUMPY", 6) != 0) {
            LOG_PRINT("Invalid .npy file: %s\n", filepath.c_str());
            return NpyArray();
        }

        char major = file.get();
        char minor = file.get();
        
        int headerLen = 0;
        if (major == 1) {
            uint16_t hlen;
            file.read(reinterpret_cast<char*>(&hlen), 2);
            headerLen = hlen;
        } else if (major == 2) {
            uint32_t hlen;
            file.read(reinterpret_cast<char*>(&hlen), 4);
            headerLen = hlen;
        }

        std::vector<char> header(headerLen);
        file.read(header.data(), headerLen);

        std::string headerStr(header.begin(), header.end());
        
        size_t shapeStart = headerStr.find("'shape': (");
        std::vector<int64_t> shape;
        if (shapeStart != std::string::npos) {
            shapeStart += 10;
            size_t shapeEnd = headerStr.find(")", shapeStart);
            std::string shapeStr = headerStr.substr(shapeStart, shapeEnd - shapeStart);
            for (char& c : shapeStr) {
                if (c == ',') c = ' ';
            }
            std::istringstream iss(shapeStr);
            int64_t dim;
            while (iss >> dim) {
                shape.push_back(dim);
            }
        }

        if (shape.empty()) {
            shape.push_back(1);
        }

        size_t totalSize = 1;
        for (auto s : shape) {
            totalSize *= s;
        }

        std::vector<float> data(totalSize);
        file.read(reinterpret_cast<char*>(data.data()), totalSize * sizeof(float));

        NpyArray arr;
        arr.shape = shape;
        arr.data = data;
        arr.isFloat32 = true;
        
        return arr;
    }
};

struct TestParams {
    float lr;
    float beta1;
    float beta2;
    float weight_decay;
    float epsilon;
    bool amsgrad;
    bool maximize;
};

TestParams parseParams(const std::string& filepath) {
    std::ifstream file(filepath);
    TestParams params = {0.001f, 0.9f, 0.999f, 0.01f, 1e-8f, false, false};
    
    std::string line;
    while (std::getline(file, line)) {
        if (line.find("lr=") != std::string::npos) {
            params.lr = std::stof(line.substr(line.find("=") + 1));
        } else if (line.find("beta1=") != std::string::npos) {
            params.beta1 = std::stof(line.substr(line.find("=") + 1));
        } else if (line.find("beta2=") != std::string::npos) {
            params.beta2 = std::stof(line.substr(line.find("=") + 1));
        } else if (line.find("weight_decay=") != std::string::npos) {
            params.weight_decay = std::stof(line.substr(line.find("=") + 1));
        } else if (line.find("epsilon=") != std::string::npos) {
            std::string epsStr = line.substr(line.find("=") + 1);
            if (epsStr.find("e") != std::string::npos) {
                params.epsilon = std::stof(epsStr);
            } else {
                params.epsilon = std::stof(epsStr);
            }
        } else if (line.find("amsgrad=") != std::string::npos) {
            params.amsgrad = (line.find("True") != std::string::npos);
        } else if (line.find("maximize=") != std::string::npos) {
            params.maximize = (line.find("True") != std::string::npos);
        }
    }
    return params;
}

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
    auto ret = aclInit(nullptr);
    if (ret != ACL_SUCCESS) {
        printf("aclInit failed. ERROR: %d\n", ret);
        return ret;
    }
    ret = aclrtSetDevice(deviceId);
    if (ret != ACL_SUCCESS) {
        printf("aclrtSetDevice failed. ERROR: %d\n", ret);
        return ret;
    }
    ret = aclrtCreateStream(stream);
    if (ret != ACL_SUCCESS) {
        printf("aclrtCreateStream failed. ERROR: %d\n", ret);
        return ret;
    }
    return 0;
}

int CreateAclTensorFromNpy(
    const NpyArray& npyArr, void** deviceAddr, aclTensor** tensor)
{
    auto size = GetShapeSize(npyArr.shape) * sizeof(float);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    ret = aclrtMemcpy(*deviceAddr, size, npyArr.data.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    std::vector<int64_t> strides(npyArr.shape.size(), 1);
    for (int64_t i = npyArr.shape.size() - 2; i >= 0; i--) {
        strides[i] = npyArr.shape[i + 1] * strides[i + 1];
    }

    *tensor = aclCreateTensor(
        npyArr.shape.data(), npyArr.shape.size(), ACL_FLOAT, strides.data(), 0, 
        aclFormat::ACL_FORMAT_ND, npyArr.shape.data(), npyArr.shape.size(),
        *deviceAddr);
    return 0;
}

bool CompareResults(const std::vector<float>& actual, const std::vector<float>& expected, 
                    const std::string& name, float rtol = 1e-5, float atol = 1e-5)
{
    if (actual.size() != expected.size()) {
        LOG_PRINT("FAIL: %s size mismatch (actual=%zu, expected=%zu)\n", 
                  name.c_str(), actual.size(), expected.size());
        return false;
    }

    int64_t errors = 0;
    int64_t maxPrint = 5;
    for (size_t i = 0; i < actual.size(); i++) {
        float diff = std::abs(actual[i] - expected[i]);
        if (diff > atol + rtol * std::abs(expected[i])) {
            errors++;
            if (errors <= maxPrint) {
                LOG_PRINT("  %s[%zu]: actual=%f, expected=%f, diff=%e\n", 
                          name.c_str(), i, actual[i], expected[i], diff);
            }
        }
    }
    
    if (errors > 0) {
        LOG_PRINT("FAIL: %s has %ld/%zu values mismatched (rtol=%e, atol=%e)\n", 
                  name.c_str(), errors, actual.size(), rtol, atol);
        return false;
    }
    
    LOG_PRINT("PASS: %s matches (rtol=%e, atol=%e)\n", name.c_str(), rtol, atol);
    return true;
}

int RunSingleTest(const std::string& testCasePath, const std::string& testCaseName)
{
    LOG_PRINT("\n========================================\n");
    LOG_PRINT("Running test case: %s\n", testCaseName.c_str());
    LOG_PRINT("========================================\n");
    
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("Init acl failed. ERROR: %d\n", ret);
        return ret;
    }

    NpyArray varNpy = NpyReader::read(testCasePath + "/var.npy");
    NpyArray mNpy = NpyReader::read(testCasePath + "/m.npy");
    NpyArray vNpy = NpyReader::read(testCasePath + "/v.npy");
    NpyArray gradNpy = NpyReader::read(testCasePath + "/grad.npy");
    NpyArray stepNpy = NpyReader::read(testCasePath + "/step.npy");
    
    NpyArray refVarNpy = NpyReader::read(testCasePath + "/ref_var.npy");
    NpyArray refMNpy = NpyReader::read(testCasePath + "/ref_m.npy");
    NpyArray refVNpy = NpyReader::read(testCasePath + "/ref_v.npy");
    
    TestParams params = parseParams(testCasePath + "/params.txt");
    
    NpyArray maxGradNormNpy;
    NpyArray refMaxGradNormNpy;
    bool hasMaxGradNorm = false;
    
    std::ifstream testFile(testCasePath + "/max_grad_norm.npy");
    if (testFile.good()) {
        hasMaxGradNorm = true;
        testFile.close();
        maxGradNormNpy = NpyReader::read(testCasePath + "/max_grad_norm.npy");
        refMaxGradNormNpy = NpyReader::read(testCasePath + "/ref_max_grad_norm.npy");
    }

    LOG_PRINT("Input shapes: var=%s, m=%s, v=%s, grad=%s, step=%s\n",
              NpyArrayToString(varNpy.shape).c_str(),
              NpyArrayToString(mNpy.shape).c_str(),
              NpyArrayToString(vNpy.shape).c_str(),
              NpyArrayToString(gradNpy.shape).c_str(),
              NpyArrayToString(stepNpy.shape).c_str());
    LOG_PRINT("Params: lr=%f, beta1=%f, beta2=%f, weight_decay=%f, epsilon=%e\n",
              params.lr, params.beta1, params.beta2, params.weight_decay, params.epsilon);
    LOG_PRINT("Params: amsgrad=%d, maximize=%d\n", params.amsgrad, params.maximize);

    void* varDeviceAddr = nullptr;
    void* mDeviceAddr = nullptr;
    void* vDeviceAddr = nullptr;
    void* gradDeviceAddr = nullptr;
    void* stepDeviceAddr = nullptr;
    void* maxGradNormDeviceAddr = nullptr;
    
    aclTensor* var = nullptr;
    aclTensor* m = nullptr;
    aclTensor* v = nullptr;
    aclTensor* grad = nullptr;
    aclTensor* step = nullptr;
    aclTensor* maxGradNorm = nullptr;

    ret = CreateAclTensorFromNpy(varNpy, &varDeviceAddr, &var);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    
    ret = CreateAclTensorFromNpy(mNpy, &mDeviceAddr, &m);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    
    ret = CreateAclTensorFromNpy(vNpy, &vDeviceAddr, &v);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    
    ret = CreateAclTensorFromNpy(gradNpy, &gradDeviceAddr, &grad);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    
    ret = CreateAclTensorFromNpy(stepNpy, &stepDeviceAddr, &step);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    if (hasMaxGradNorm) {
        ret = CreateAclTensorFromNpy(maxGradNormNpy, &maxGradNormDeviceAddr, &maxGradNorm);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
    }

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    
    // DEBUG: Print parameters being passed to ACLNN
    LOG_PRINT("[DEBUG TEST] Calling GetWorkspaceSize with: lr=%.6f, beta1=%.6f, beta2=%.6f, weight_decay=%.6f, epsilon=%.9f, amsgrad=%d, maximize=%d\n",
              params.lr, params.beta1, params.beta2, params.weight_decay, params.epsilon, params.amsgrad, params.maximize);
    
    // DEBUG: Print input values
    float* varHost = (float*)malloc(1024 * sizeof(float));
    float* mHost = (float*)malloc(1024 * sizeof(float));
    float* vHost = (float*)malloc(1024 * sizeof(float));
    float* gradHost = (float*)malloc(1024 * sizeof(float));
    aclrtMemcpy(varHost, 1024 * sizeof(float), varDeviceAddr, 1024 * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
    aclrtMemcpy(mHost, 1024 * sizeof(float), mDeviceAddr, 1024 * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
    aclrtMemcpy(vHost, 1024 * sizeof(float), vDeviceAddr, 1024 * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
    aclrtMemcpy(gradHost, 1024 * sizeof(float), gradDeviceAddr, 1024 * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
    LOG_PRINT("[DEBUG TEST] Input: var[0]=%.8f, m[0]=%.8f, v[0]=%.8f, grad[0]=%.8f\n",
              varHost[0], mHost[0], vHost[0], gradHost[0]);
    free(varHost); free(mHost); free(vHost); free(gradHost);
    
    ret = aclnnMyApplyAdamWV2GetWorkspaceSize(
        var, m, v, maxGradNorm, grad, step,
        params.lr, params.beta1, params.beta2, params.weight_decay, 
        params.epsilon, params.amsgrad, params.maximize,
        &workspaceSize, &executor);
    
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclnnMyApplyAdamWV2GetWorkspaceSize failed. ERROR: %d\n", ret);
        const char* errorMsg = aclGetRecentErrMsg();
        if (errorMsg) {
            LOG_PRINT("Error message: %s\n", errorMsg);
        }
        return ret;
    }

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }

    ret = aclnnMyApplyAdamWV2(workspaceAddr, workspaceSize, executor, stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclnnMyApplyAdamWV2 failed. ERROR: %d\n", ret);
        const char* errorMsg = aclGetRecentErrMsg();
        if (errorMsg) {
            LOG_PRINT("Error message: %s\n", errorMsg);
        }
        return ret;
    }

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    auto size = GetShapeSize(varNpy.shape);
    
    std::vector<float> varResultData(size, 0);
    ret = aclrtMemcpy(
        varResultData.data(), varResultData.size() * sizeof(varResultData[0]), 
        varDeviceAddr, size * sizeof(varResultData[0]),
        ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    
    std::vector<float> mResultData(size, 0);
    ret = aclrtMemcpy(
        mResultData.data(), mResultData.size() * sizeof(mResultData[0]), 
        mDeviceAddr, size * sizeof(mResultData[0]),
        ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    
    std::vector<float> vResultData(size, 0);
    ret = aclrtMemcpy(
        vResultData.data(), vResultData.size() * sizeof(vResultData[0]), 
        vDeviceAddr, size * sizeof(vResultData[0]),
        ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    LOG_PRINT("\n=== Comparing results with reference ===\n");
    
    bool pass = true;
    pass = CompareResults(varResultData, refVarNpy.data, "var") && pass;
    pass = CompareResults(mResultData, refMNpy.data, "m") && pass;
    pass = CompareResults(vResultData, refVNpy.data, "v") && pass;

    if (hasMaxGradNorm) {
        std::vector<float> maxGradNormResultData(1, 0);
        ret = aclrtMemcpy(
            maxGradNormResultData.data(), maxGradNormResultData.size() * sizeof(float), 
            maxGradNormDeviceAddr, sizeof(float),
            ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
        pass = CompareResults(maxGradNormResultData, refMaxGradNormNpy.data, "max_grad_norm") && pass;
    }

    aclDestroyTensor(var);
    aclDestroyTensor(m);
    aclDestroyTensor(v);
    aclDestroyTensor(grad);
    aclDestroyTensor(step);
    if (maxGradNorm != nullptr) {
        aclDestroyTensor(maxGradNorm);
    }

    aclrtFree(varDeviceAddr);
    aclrtFree(mDeviceAddr);
    aclrtFree(vDeviceAddr);
    aclrtFree(gradDeviceAddr);
    aclrtFree(stepDeviceAddr);
    if (maxGradNormDeviceAddr != nullptr) {
        aclrtFree(maxGradNormDeviceAddr);
    }
    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    return pass ? 0 : 1;
}

std::string NpyArrayToString(const std::vector<int64_t>& shape)
{
    std::ostringstream oss;
    oss << "(";
    for (size_t i = 0; i < shape.size(); i++) {
        oss << shape[i];
        if (i < shape.size() - 1) {
            oss << ", ";
        }
    }
    oss << ")";
    return oss.str();
}

int main(int argc, char* argv[])
{
    setbuf(stdout, NULL);
    setbuf(stderr, NULL);
    
    std::string testDataDir = "/mnt/workspace/gitCode/ascendc-agent/examples/operator-develop-agents/ops-math/math/my_apply_adam_w_v2/tests/st/test_data";
    
    if (argc > 1) {
        testDataDir = argv[1];
    }
    
    std::vector<std::string> testCases = {
        "L0-FUNC-001_basic_adam_w_fp32_1d",
        "L0-FUNC-005_maximize_fp32",
        "L0-FUNC-006_amsgrad_fp32",
        "L0-FUNC-007_maximize_amsgrad_fp32"
    };

    if (argc > 2) {
        testCases.clear();
        for (int i = 2; i < argc; i++) {
            testCases.push_back(argv[i]);
        }
    }

    LOG_PRINT("==============================================\n");
    LOG_PRINT("C++ ST Test for aclnnMyApplyAdamWV2\n");
    LOG_PRINT("==============================================\n");
    LOG_PRINT("Test data directory: %s\n", testDataDir.c_str());
    LOG_PRINT("Number of test cases: %zu\n", testCases.size());

    int passed = 0;
    int failed = 0;
    
    for (const auto& testCase : testCases) {
        std::string testPath = testDataDir + "/" + testCase;
        int result = RunSingleTest(testPath, testCase);
        if (result == 0) {
            passed++;
        } else {
            failed++;
        }
    }

    LOG_PRINT("\n========================================\n");
    LOG_PRINT("Test Summary\n");
    LOG_PRINT("========================================\n");
    LOG_PRINT("Total: %d, Passed: %d, Failed: %d\n", 
              passed + failed, passed, failed);
    
    if (failed > 0) {
        LOG_PRINT("STATUS: FAILED\n");
        return 1;
    }
    
    LOG_PRINT("STATUS: PASSED\n");
    return 0;
}
