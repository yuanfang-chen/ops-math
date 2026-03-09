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
#include <fstream>
#include <sstream>
#include <string>
#include <algorithm>
#include <random>
#include <cstring>
#include "acl/acl.h"
#include "aclnn/acl_meta.h"  // aclTensor等类型定义
#include "aclnn_my_apply_adamw.h"  // 真实算子头文件

// 注意：aclTensor等类型在aclnn/acl_meta.h中定义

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

// ========================================
// CPU Golden 计算函数（AdamW算法）
// ========================================

/**
 * AdamW算法的CPU实现
 * 参考：PyTorch torch.optim.AdamW
 * 
 * 算法：
 * 1. exp_avg = beta1 * exp_avg + (1 - beta1) * grad
 * 2. exp_avg_sq = beta2 * exp_avg_sq + (1 - beta2) * grad * grad
 * 3. bias_correction1 = 1 - beta1^step
 * 4. bias_correction2 = 1 - beta2^step
 * 5. exp_avg_hat = exp_avg / bias_correction1
 * 6. exp_avg_sq_hat = exp_avg_sq / bias_correction2
 * 7. var = var - lr * (exp_avg_hat / (sqrt(exp_avg_sq_hat) + epsilon) + weight_decay * var)
 */
template <typename T>
void ComputeAdamWGolden(
    const T* var_input,
    const T* grad_input,
    const T* exp_avg_input,
    const T* exp_avg_sq_input,
    T* var_output,
    T* exp_avg_output,
    T* exp_avg_sq_output,
    size_t size,
    float learning_rate,
    float beta1,
    float beta2,
    float epsilon,
    float weight_decay,
    int64_t step)
{
    // 计算偏差修正
    float bias_correction1 = 1.0f - std::pow(beta1, step);
    float bias_correction2 = 1.0f - std::pow(beta2, step);
    
    // 计算学习率（PyTorch风格：lr / bias_correction1）
    float step_size = learning_rate / bias_correction1;
    
    for (size_t i = 0; i < size; ++i) {
        float var_val = static_cast<float>(var_input[i]);
        float grad_val = static_cast<float>(grad_input[i]);
        float exp_avg_val = static_cast<float>(exp_avg_input[i]);
        float exp_avg_sq_val = static_cast<float>(exp_avg_sq_input[i]);
        
        // 1. 更新一阶动量
        exp_avg_val = beta1 * exp_avg_val + (1.0f - beta1) * grad_val;
        
        // 2. 更新二阶动量
        float grad_sq = grad_val * grad_val;
        exp_avg_sq_val = beta2 * exp_avg_sq_val + (1.0f - beta2) * grad_sq;
        
        // 3. 偏差修正
        float exp_avg_hat = exp_avg_val / bias_correction1;
        float exp_avg_sq_hat = exp_avg_sq_val / bias_correction2;
        
        // 4. 更新参数（AdamW：权重衰减解耦）
        float denom = std::sqrt(exp_avg_sq_hat) + epsilon;
        var_val = var_val - step_size * (exp_avg_hat / denom + weight_decay * var_val);
        
        // 输出
        var_output[i] = static_cast<T>(var_val);
        exp_avg_output[i] = static_cast<T>(exp_avg_val);
        exp_avg_sq_output[i] = static_cast<T>(exp_avg_sq_val);
    }
}

// ========================================
// 精度比对函数
// ========================================

/**
 * 精度比对函数
 * 
 * Args:
 *     golden: CPU golden结果
 *     actual: NPU实际输出
 *     size: 元素数量
 *     dtype: 数据类型（"float32", "float16", "bfloat16"）
 * 
 * Returns:
 *     bool: 是否通过精度验证
 */
bool CompareResults(
    const float* golden,
    const float* actual,
    size_t size,
    const std::string& dtype,
    float& max_rel_error,
    float& max_abs_error,
    float& error_percentage)
{
    // 根据数据类型设置精度阈值
    float rel_threshold;
    float abs_threshold;
    float pct_threshold = 0.001f;  // 0.1%
    
    if (dtype == "float32") {
        rel_threshold = 1e-5f;
        abs_threshold = 1e-6f;
    } else if (dtype == "float16") {
        rel_threshold = 1e-3f;
        abs_threshold = 1e-4f;
    } else if (dtype == "bfloat16") {
        rel_threshold = 1e-2f;
        abs_threshold = 1e-3f;
    } else {
        rel_threshold = 1e-5f;
        abs_threshold = 1e-6f;
    }
    
    max_rel_error = 0.0f;
    max_abs_error = 0.0f;
    int error_count = 0;
    
    for (size_t i = 0; i < size; ++i) {
        float abs_error = std::abs(golden[i] - actual[i]);
        float rel_error = 0.0f;
        
        // 避免除零
        if (std::abs(golden[i]) > 1e-8f) {
            rel_error = abs_error / std::abs(golden[i]);
        } else {
            rel_error = abs_error;  // golden接近0时，使用绝对误差
        }
        
        max_abs_error = std::max(max_abs_error, abs_error);
        max_rel_error = std::max(max_rel_error, rel_error);
        
        // 判断是否超过阈值
        if (rel_error > rel_threshold && abs_error > abs_threshold) {
            error_count++;
        }
    }
    
    error_percentage = static_cast<float>(error_count) / size;
    
    // 验证条件：最大相对误差 < 阈值 且 误差比例 < 0.1%
    bool passed = (max_rel_error < rel_threshold) && (error_percentage < pct_threshold);
    
    return passed;
}

// ========================================
// 辅助函数
// ========================================

// Float to Half (FP16) 转换
uint16_t float_to_half(float f) {
    uint32_t x = *((uint32_t*)&f);
    uint32_t sign = (x >> 31) & 0x1;
    int32_t exp = ((x >> 23) & 0xFF) - 127 + 15;
    uint32_t mantissa = x & 0x7FFFFF;
    
    if (exp <= 0) {
        // 下溢出或接近0
        return (sign << 15);
    } else if (exp >= 31) {
        // 上溢出或无穷大
        return (sign << 15) | 0x7FFF;
    }
    
    uint16_t half = (sign << 15) | ((exp & 0x1F) << 10) | ((mantissa >> 13) & 0x3FF);
    return half;
}

// Float to BFloat16 转换
uint16_t float_to_bfloat16(float f) {
    uint32_t x = *((uint32_t*)&f);
    return (x >> 16) & 0xFFFF;
}

// Half (FP16) to Float 转换
float half_to_float(uint16_t h) {
    uint32_t sign = (h >> 15) & 0x1;
    uint32_t exp = (h >> 10) & 0x1F;
    uint32_t mantissa = h & 0x3FF;
    
    if (exp == 0) {
        if (mantissa == 0) {
            // Zero
            uint32_t f = sign << 31;
            return *((float*)&f);
        } else {
            // Denormalized number
            exp = 1;
            while ((mantissa & 0x400) == 0) {
                mantissa <<= 1;
                exp--;
            }
            mantissa &= 0x3FF;
            exp += (-15 + 127);
        }
    } else if (exp == 31) {
        // Infinity or NaN
        uint32_t f = (sign << 31) | 0x7F800000 | (mantissa << 13);
        return *((float*)&f);
    } else {
        exp = exp - 15 + 127;
    }
    
    uint32_t f = (sign << 31) | (exp << 23) | (mantissa << 13);
    return *((float*)&f);
}

// BFloat16 to Float 转换
float bfloat16_to_float(uint16_t bf) {
    uint32_t f = ((uint32_t)bf) << 16;
    return *((float*)&f);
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

// 解析shape字符串 "[1024, 1024]" -> vector<int64_t>
std::vector<int64_t> ParseShape(const std::string& shapeStr) {
    std::vector<int64_t> shape;
    std::string s = shapeStr;
    
    // 移除方括号
    s.erase(std::remove(s.begin(), s.end(), '['), s.end());
    s.erase(std::remove(s.begin(), s.end(), ']'), s.end());
    
    // 分割逗号
    std::stringstream ss(s);
    std::string token;
    while (std::getline(ss, token, ',')) {
        // 移除空格
        token.erase(0, token.find_first_not_of(" \t\n\r"));
        token.erase(token.find_last_not_of(" \t\n\r") + 1);
        if (!token.empty()) {
            shape.push_back(std::stoll(token));
        }
    }
    
    return shape;
}

// 解析dtype字符串
aclDataType ParseDtype(const std::string& dtypeStr) {
    if (dtypeStr == "float32") return ACL_FLOAT;
    if (dtypeStr == "float16") return ACL_FLOAT16;
    if (dtypeStr == "bfloat16") return ACL_BF16;
    return ACL_FLOAT;  // 默认
}

// 获取dtype字符串（用于精度比对）
std::string GetDtypeString(aclDataType dtype) {
    switch (dtype) {
        case ACL_FLOAT: return "float32";
        case ACL_FLOAT16: return "float16";
        case ACL_BF16: return "bfloat16";
        default: return "float32";
    }
}

// ========================================
// 测试用例结构
// ========================================

struct TestCase {
    std::string caseId;
    std::string caseName;
    std::vector<int64_t> shape;
    aclDataType dtype;
    float learningRate;
    float beta1;
    float beta2;
    float epsilon;
    float weightDecay;
    int64_t step;
    std::string expectedResult;
    float precisionThd;
};

// 正确解析CSV行（处理带引号的字段）
std::vector<std::string> ParseCSVLine(const std::string& line) {
    std::vector<std::string> fields;
    std::string field;
    bool inQuotes = false;
    
    for (size_t i = 0; i < line.size(); ++i) {
        char c = line[i];
        
        if (c == '"') {
            inQuotes = !inQuotes;
        } else if (c == ',' && !inQuotes) {
            fields.push_back(field);
            field.clear();
        } else {
            field += c;
        }
    }
    fields.push_back(field);  // 添加最后一个字段
    
    return fields;
}

// 从CSV加载测试用例（简化版，仅读取L0级别）
std::vector<TestCase> LoadTestCasesFromCSV(const std::string& csvPath) {
    std::vector<TestCase> cases;
    std::ifstream file(csvPath);
    
    if (!file.is_open()) {
        LOG_PRINT("Failed to open CSV file: %s\n", csvPath.c_str());
        return cases;
    }
    
    std::string line;
    bool isFirstLine = true;
    
    while (std::getline(file, line)) {
        if (isFirstLine) {
            isFirstLine = false;
            continue;  // 跳过标题行
        }
        
        // 使用正确的CSV解析函数
        std::vector<std::string> fields = ParseCSVLine(line);
        
        if (fields.size() < 32) continue;  // 字段不足（需要32个字段）
        
        TestCase tc;
        tc.caseId = fields[0];
        tc.caseName = fields[1];
        tc.shape = ParseShape(fields[3]);  // input_tensor_var_shape
        tc.dtype = ParseDtype(fields[4]);   // input_tensor_var_dtype
        tc.learningRate = std::stof(fields[14]);  // attr_learning_rate_value
        tc.beta1 = std::stof(fields[17]);         // attr_beta1_value
        tc.beta2 = std::stof(fields[20]);         // attr_beta2_value
        tc.epsilon = std::stof(fields[23]);       // attr_epsilon_value
        tc.weightDecay = std::stof(fields[26]);   // attr_weight_decay_value
        tc.step = std::stoll(fields[29]);         // attr_step_value
        tc.expectedResult = fields[30];           // expected_result
        tc.precisionThd = std::stof(fields[31]);  // precision_thd
        
        // 仅加载L0级别用例
        if (tc.caseId.find("L0") != std::string::npos) {
            cases.push_back(tc);
        }
    }
    
    file.close();
    return cases;
}

// ========================================
// 单个测试用例执行函数
// ========================================

int ExecuteTestCase(const TestCase& tc, aclrtStream stream, int32_t deviceId)
{
    LOG_PRINT("\n========================================\n");
    LOG_PRINT("TestCase: %s - %s\n", tc.caseId.c_str(), tc.caseName.c_str());
    LOG_PRINT("========================================\n");
    
    int64_t totalSize = GetShapeSize(tc.shape);
    LOG_PRINT("Shape: [");
    for (size_t i = 0; i < tc.shape.size(); ++i) {
        LOG_PRINT("%ld", tc.shape[i]);
        if (i < tc.shape.size() - 1) LOG_PRINT(", ");
    }
    LOG_PRINT("], Total elements: %ld\n", totalSize);
    LOG_PRINT("Dtype: %s\n", GetDtypeString(tc.dtype).c_str());
    LOG_PRINT("Hyperparams: lr=%e, beta1=%f, beta2=%f, eps=%e, wd=%f, step=%ld\n",
              tc.learningRate, tc.beta1, tc.beta2, tc.epsilon, tc.weightDecay, tc.step);
    
    // 准备输入数据
    std::vector<float> varHostData(totalSize);
    std::vector<float> gradHostData(totalSize);
    std::vector<float> expAvgHostData(totalSize);
    std::vector<float> expAvgSqHostData(totalSize);
    
    // 使用固定随机种子生成数据（便于复现）
    std::mt19937 gen(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    
    for (int64_t i = 0; i < totalSize; ++i) {
        varHostData[i] = dist(gen);
        gradHostData[i] = dist(gen) * 0.1f;  // 梯度较小
        expAvgHostData[i] = 0.0f;  // 初始动量为0
        expAvgSqHostData[i] = 0.0f;
    }
    
    // 特殊用例处理（边界条件）
    if (tc.caseName.find("grad_all_zero") != std::string::npos) {
        std::fill(gradHostData.begin(), gradHostData.end(), 0.0f);
    }
    if (tc.caseName.find("var_all_zero") != std::string::npos) {
        std::fill(varHostData.begin(), varHostData.end(), 0.0f);
    }
    if (tc.caseName.find("exp_avg_all_zero") != std::string::npos) {
        std::fill(expAvgHostData.begin(), expAvgHostData.end(), 0.0f);
    }
    if (tc.caseName.find("exp_avg_sq_all_zero") != std::string::npos) {
        std::fill(expAvgSqHostData.begin(), expAvgSqHostData.end(), 0.0f);
    }
    
    // ========================================
    // CPU Golden计算
    // ========================================
    
    std::vector<float> varGolden(totalSize);
    std::vector<float> expAvgGolden(totalSize);
    std::vector<float> expAvgSqGolden(totalSize);
    
    ComputeAdamWGolden(
        varHostData.data(),
        gradHostData.data(),
        expAvgHostData.data(),
        expAvgSqHostData.data(),
        varGolden.data(),
        expAvgGolden.data(),
        expAvgSqGolden.data(),
        totalSize,
        tc.learningRate,
        tc.beta1,
        tc.beta2,
        tc.epsilon,
        tc.weightDecay,
        tc.step
    );
    
    LOG_PRINT("✓ CPU Golden computation completed\n");
    
    // ========================================
    // NPU执行
    // ========================================
    
    aclTensor* var = nullptr;
    void* varDeviceAddr = nullptr;
    aclTensor* grad = nullptr;
    void* gradDeviceAddr = nullptr;
    aclTensor* expAvg = nullptr;
    void* expAvgDeviceAddr = nullptr;
    aclTensor* expAvgSq = nullptr;
    void* expAvgSqDeviceAddr = nullptr;
    
    int ret = 0;  // 声明在作用域外
    
    // 根据dtype创建张量（需要数据类型转换）
    if (tc.dtype == ACL_FLOAT) {
        // FP32: 直接使用float数据
        ret = CreateAclTensor(varHostData, tc.shape, &varDeviceAddr, tc.dtype, &var);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Create var tensor failed\n"); return ret);
        
        ret = CreateAclTensor(gradHostData, tc.shape, &gradDeviceAddr, tc.dtype, &grad);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Create grad tensor failed\n"); return ret);
        
        ret = CreateAclTensor(expAvgHostData, tc.shape, &expAvgDeviceAddr, tc.dtype, &expAvg);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Create exp_avg tensor failed\n"); return ret);
        
        ret = CreateAclTensor(expAvgSqHostData, tc.shape, &expAvgSqDeviceAddr, tc.dtype, &expAvgSq);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Create exp_avg_sq tensor failed\n"); return ret);
    } else if (tc.dtype == ACL_FLOAT16) {
        // FP16: 需要将float转换为half
        std::vector<uint16_t> varHalfData(totalSize);
        std::vector<uint16_t> gradHalfData(totalSize);
        std::vector<uint16_t> expAvgHalfData(totalSize);
        std::vector<uint16_t> expAvgSqHalfData(totalSize);
        
        // 简单的float到half转换（保留符号位、指数和尾数）
        for (int64_t i = 0; i < totalSize; ++i) {
            varHalfData[i] = float_to_half(varHostData[i]);
            gradHalfData[i] = float_to_half(gradHostData[i]);
            expAvgHalfData[i] = float_to_half(expAvgHostData[i]);
            expAvgSqHalfData[i] = float_to_half(expAvgSqHostData[i]);
        }
        
        ret = CreateAclTensor(varHalfData, tc.shape, &varDeviceAddr, tc.dtype, &var);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Create var tensor failed\n"); return ret);
        
        ret = CreateAclTensor(gradHalfData, tc.shape, &gradDeviceAddr, tc.dtype, &grad);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Create grad tensor failed\n"); return ret);
        
        ret = CreateAclTensor(expAvgHalfData, tc.shape, &expAvgDeviceAddr, tc.dtype, &expAvg);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Create exp_avg tensor failed\n"); return ret);
        
        ret = CreateAclTensor(expAvgSqHalfData, tc.shape, &expAvgSqDeviceAddr, tc.dtype, &expAvgSq);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Create exp_avg_sq tensor failed\n"); return ret);
    } else if (tc.dtype == ACL_BF16) {
        // BF16: 需要将float转换为bfloat16
        std::vector<uint16_t> varBf16Data(totalSize);
        std::vector<uint16_t> gradBf16Data(totalSize);
        std::vector<uint16_t> expAvgBf16Data(totalSize);
        std::vector<uint16_t> expAvgSqBf16Data(totalSize);
        
        // 简单的float到bfloat16转换
        for (int64_t i = 0; i < totalSize; ++i) {
            varBf16Data[i] = float_to_bfloat16(varHostData[i]);
            gradBf16Data[i] = float_to_bfloat16(gradHostData[i]);
            expAvgBf16Data[i] = float_to_bfloat16(expAvgHostData[i]);
            expAvgSqBf16Data[i] = float_to_bfloat16(expAvgSqHostData[i]);
        }
        
        ret = CreateAclTensor(varBf16Data, tc.shape, &varDeviceAddr, tc.dtype, &var);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Create var tensor failed\n"); return ret);
        
        ret = CreateAclTensor(gradBf16Data, tc.shape, &gradDeviceAddr, tc.dtype, &grad);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Create grad tensor failed\n"); return ret);
        
        ret = CreateAclTensor(expAvgBf16Data, tc.shape, &expAvgDeviceAddr, tc.dtype, &expAvg);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Create exp_avg tensor failed\n"); return ret);
        
        ret = CreateAclTensor(expAvgSqBf16Data, tc.shape, &expAvgSqDeviceAddr, tc.dtype, &expAvgSq);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Create exp_avg_sq tensor failed\n"); return ret);
    }
    
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor;
    
    LOG_PRINT("Using REAL NPU mode\n");
    
    ret = aclnnMyApplyAdamwGetWorkspaceSize(
        var, grad, expAvg, expAvgSq,
        tc.learningRate, tc.beta1, tc.beta2, tc.epsilon, tc.weightDecay, tc.step,
        var, expAvg, expAvgSq,
        &workspaceSize, &executor);
    
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclnnMyApplyAdamwGetWorkspaceSize failed. ERROR: %d\n", ret);
        
        // 如果预期失败，返回成功
        if (tc.expectedResult.find("FAIL") != std::string::npos) {
            LOG_PRINT("✓ Test passed (expected failure)\n");
            return 0;
        }
        return ret;
    }
    
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }
    
    ret = aclnnMyApplyAdamw(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnMyApplyAdamw failed. ERROR: %d\n", ret); return ret);
    
    ret = aclrtSynchronizeStream(stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret);
        // 获取详细错误信息
        const char* error_msg = aclGetRecentErrMsg();
        if (error_msg != nullptr && strlen(error_msg) > 0) {
            LOG_PRINT("Error details: %s\n", error_msg);
        }
        return ret;
    }
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);
    
    // 拷贝NPU输出到Host（需要根据dtype转换）
    std::vector<float> varNpuOutput(totalSize);
    std::vector<float> expAvgNpuOutput(totalSize);
    std::vector<float> expAvgSqNpuOutput(totalSize);
    
    if (tc.dtype == ACL_FLOAT) {
        // FP32: 直接拷贝
        ret = aclrtMemcpy(varNpuOutput.data(), totalSize * sizeof(float), varDeviceAddr, 
                          totalSize * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Copy var output failed\n"); return ret);
        
        ret = aclrtMemcpy(expAvgNpuOutput.data(), totalSize * sizeof(float), expAvgDeviceAddr,
                          totalSize * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Copy exp_avg output failed\n"); return ret);
        
        ret = aclrtMemcpy(expAvgSqNpuOutput.data(), totalSize * sizeof(float), expAvgSqDeviceAddr,
                          totalSize * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Copy exp_avg_sq output failed\n"); return ret);
    } else if (tc.dtype == ACL_FLOAT16) {
        // FP16: 拷贝后转换为float
        std::vector<uint16_t> varHalfOutput(totalSize);
        std::vector<uint16_t> expAvgHalfOutput(totalSize);
        std::vector<uint16_t> expAvgSqHalfOutput(totalSize);
        
        ret = aclrtMemcpy(varHalfOutput.data(), totalSize * sizeof(uint16_t), varDeviceAddr, 
                          totalSize * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Copy var output failed\n"); return ret);
        
        ret = aclrtMemcpy(expAvgHalfOutput.data(), totalSize * sizeof(uint16_t), expAvgDeviceAddr,
                          totalSize * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Copy exp_avg output failed\n"); return ret);
        
        ret = aclrtMemcpy(expAvgSqHalfOutput.data(), totalSize * sizeof(uint16_t), expAvgSqDeviceAddr,
                          totalSize * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Copy exp_avg_sq output failed\n"); return ret);
        
        // 转换为float
        for (int64_t i = 0; i < totalSize; ++i) {
            varNpuOutput[i] = half_to_float(varHalfOutput[i]);
            expAvgNpuOutput[i] = half_to_float(expAvgHalfOutput[i]);
            expAvgSqNpuOutput[i] = half_to_float(expAvgSqHalfOutput[i]);
        }
    } else if (tc.dtype == ACL_BF16) {
        // BF16: 拷贝后转换为float
        std::vector<uint16_t> varBf16Output(totalSize);
        std::vector<uint16_t> expAvgBf16Output(totalSize);
        std::vector<uint16_t> expAvgSqBf16Output(totalSize);
        
        ret = aclrtMemcpy(varBf16Output.data(), totalSize * sizeof(uint16_t), varDeviceAddr, 
                          totalSize * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Copy var output failed\n"); return ret);
        
        ret = aclrtMemcpy(expAvgBf16Output.data(), totalSize * sizeof(uint16_t), expAvgDeviceAddr,
                          totalSize * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Copy exp_avg output failed\n"); return ret);
        
        ret = aclrtMemcpy(expAvgSqBf16Output.data(), totalSize * sizeof(uint16_t), expAvgSqDeviceAddr,
                          totalSize * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Copy exp_avg_sq output failed\n"); return ret);
        
        // 转换为float
        for (int64_t i = 0; i < totalSize; ++i) {
            varNpuOutput[i] = bfloat16_to_float(varBf16Output[i]);
            expAvgNpuOutput[i] = bfloat16_to_float(expAvgBf16Output[i]);
            expAvgSqNpuOutput[i] = bfloat16_to_float(expAvgSqBf16Output[i]);
        }
    }
    
    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }
    
    // ========================================
    // 精度比对
    // ========================================
    
    std::string dtypeStr = GetDtypeString(tc.dtype);
    float maxRelErrorVar, maxAbsErrorVar, errorPctVar;
    float maxRelErrorExpAvg, maxAbsErrorExpAvg, errorPctExpAvg;
    float maxRelErrorExpAvgSq, maxAbsErrorExpAvgSq, errorPctExpAvgSq;
    
    bool varPassed = CompareResults(varGolden.data(), varNpuOutput.data(), totalSize, dtypeStr,
                                     maxRelErrorVar, maxAbsErrorVar, errorPctVar);
    bool expAvgPassed = CompareResults(expAvgGolden.data(), expAvgNpuOutput.data(), totalSize, dtypeStr,
                                        maxRelErrorExpAvg, maxAbsErrorExpAvg, errorPctExpAvg);
    bool expAvgSqPassed = CompareResults(expAvgSqGolden.data(), expAvgSqNpuOutput.data(), totalSize, dtypeStr,
                                          maxRelErrorExpAvgSq, maxAbsErrorExpAvgSq, errorPctExpAvgSq);
    
    LOG_PRINT("\n--- Accuracy Comparison Results ---\n");
    LOG_PRINT("var:\n");
    LOG_PRINT("  Max Relative Error: %e (threshold: %e)\n", maxRelErrorVar, tc.precisionThd);
    LOG_PRINT("  Max Absolute Error: %e\n", maxAbsErrorVar);
    LOG_PRINT("  Error Percentage: %f%%\n", errorPctVar * 100);
    LOG_PRINT("  Status: %s\n", varPassed ? "PASS ✓" : "FAIL ✗");
    
    LOG_PRINT("exp_avg:\n");
    LOG_PRINT("  Max Relative Error: %e\n", maxRelErrorExpAvg);
    LOG_PRINT("  Max Absolute Error: %e\n", maxAbsErrorExpAvg);
    LOG_PRINT("  Error Percentage: %f%%\n", errorPctExpAvg * 100);
    LOG_PRINT("  Status: %s\n", expAvgPassed ? "PASS ✓" : "FAIL ✗");
    
    LOG_PRINT("exp_avg_sq:\n");
    LOG_PRINT("  Max Relative Error: %e\n", maxRelErrorExpAvgSq);
    LOG_PRINT("  Max Absolute Error: %e\n", maxAbsErrorExpAvgSq);
    LOG_PRINT("  Error Percentage: %f%%\n", errorPctExpAvgSq * 100);
    LOG_PRINT("  Status: %s\n", expAvgSqPassed ? "PASS ✓" : "FAIL ✗");
    
    bool allPassed = varPassed && expAvgPassed && expAvgSqPassed;
    
    // ========================================
    // 清理资源
    // ========================================
    
    aclDestroyTensor(var);
    aclDestroyTensor(grad);
    aclDestroyTensor(expAvg);
    aclDestroyTensor(expAvgSq);
    
    aclrtFree(varDeviceAddr);
    aclrtFree(gradDeviceAddr);
    aclrtFree(expAvgDeviceAddr);
    aclrtFree(expAvgSqDeviceAddr);
    
    if (allPassed) {
        LOG_PRINT("\n✓ Test Case PASSED: %s\n", tc.caseId.c_str());
    } else {
        LOG_PRINT("\n✗ Test Case FAILED: %s\n", tc.caseId.c_str());
    }
    
    return allPassed ? 0 : -1;
}

// ========================================
// 主函数
// ========================================

void PrintUsage(const char* programName) {
    LOG_PRINT("Usage: %s [options]\n", programName);
    LOG_PRINT("Options:\n");
    LOG_PRINT("  --csv <path>      Path to test case CSV file\n");
    LOG_PRINT("  --case <case_id>  Run specific test case (e.g., OP-MyApplyAdamw-L0-001)\n");
    LOG_PRINT("  --all             Run all L0 test cases\n");
    LOG_PRINT("  --help            Show this help message\n");
    LOG_PRINT("\nExamples:\n");
    LOG_PRINT("  %s --csv testcases.csv --all\n", programName);
    LOG_PRINT("  %s --csv testcases.csv --case OP-MyApplyAdamw-L0-001\n", programName);
}

int main(int argc, char* argv[])
{
    // 解析命令行参数
    std::string csvPath;
    std::string specificCase;
    bool runAll = false;
    
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--csv" && i + 1 < argc) {
            csvPath = argv[++i];
        } else if (arg == "--case" && i + 1 < argc) {
            specificCase = argv[++i];
        } else if (arg == "--all") {
            runAll = true;
        } else if (arg == "--help") {
            PrintUsage(argv[0]);
            return 0;
        }
    }
    
    // 如果没有指定CSV，运行内置的示例测试
    if (csvPath.empty()) {
        LOG_PRINT("========================================\n");
        LOG_PRINT("  MyApplyAdamw ST Test (Built-in Demo)\n");
        LOG_PRINT("========================================\n");
        LOG_PRINT("No CSV file specified, running built-in demo test.\n");
        LOG_PRINT("Use --csv <path> to specify test case file.\n\n");
        
        int32_t deviceId = 0;
        aclrtStream stream;
        auto ret = Init(deviceId, &stream);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);
        
        // 运行一个简单的示例测试
        TestCase demoCase;
        demoCase.caseId = "DEMO-001";
        demoCase.caseName = "demo_test";
        demoCase.shape = {32, 128};
        demoCase.dtype = ACL_FLOAT;
        demoCase.learningRate = 0.001f;
        demoCase.beta1 = 0.9f;
        demoCase.beta2 = 0.999f;
        demoCase.epsilon = 1e-8f;
        demoCase.weightDecay = 0.01f;
        demoCase.step = 100;
        demoCase.expectedResult = "PASS";
        demoCase.precisionThd = 1e-5f;
        
        int result = ExecuteTestCase(demoCase, stream, deviceId);
        
        aclrtDestroyStream(stream);
        aclrtResetDevice(deviceId);
        aclFinalize();
        
        return result;
    }
    
    // 加载测试用例
    LOG_PRINT("Loading test cases from: %s\n", csvPath.c_str());
    auto testCases = LoadTestCasesFromCSV(csvPath);
    LOG_PRINT("Loaded %zu L0 test cases\n\n", testCases.size());
    
    if (testCases.empty()) {
        LOG_PRINT("No test cases found!\n");
        return -1;
    }
    
    // 初始化ACL
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);
    
    // 执行测试
    int passCount = 0;
    int failCount = 0;
    
    for (const auto& tc : testCases) {
        // 如果指定了特定用例，只运行该用例
        if (!specificCase.empty() && tc.caseId != specificCase) {
            continue;
        }
        
        int result = ExecuteTestCase(tc, stream, deviceId);
        
        if (result == 0) {
            passCount++;
        } else {
            failCount++;
        }
        
        // 如果只运行特定用例，执行完就退出
        if (!specificCase.empty()) {
            break;
        }
    }
    
    // 清理
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    
    // 打印总结
    LOG_PRINT("\n========================================\n");
    LOG_PRINT("           Test Summary\n");
    LOG_PRINT("========================================\n");
    LOG_PRINT("Total:  %d\n", passCount + failCount);
    LOG_PRINT("Passed: %d\n", passCount);
    LOG_PRINT("Failed: %d\n", failCount);
    LOG_PRINT("========================================\n");
    
    return (failCount == 0) ? 0 : -1;
}
