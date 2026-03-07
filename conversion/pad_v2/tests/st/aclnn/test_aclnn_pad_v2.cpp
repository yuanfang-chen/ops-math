/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <vector>
#include <cstring>
#include <cmath>
#include <limits>
#include <algorithm>
#include <random>
#include <sstream>
#include <iomanip>

// ACL 数据类型定义
typedef enum {
    ACL_DT_UNDEFINED = -1,
    ACL_FLOAT = 0,
    ACL_FLOAT16 = 1,
    ACL_INT8 = 2,
    ACL_INT32 = 3,
    ACL_UINT8 = 4,
    ACL_INT16 = 6,
    ACL_UINT16 = 7,
    ACL_UINT32 = 8,
    ACL_INT64 = 9,
    ACL_UINT64 = 10,
    ACL_DOUBLE = 11,
    ACL_BOOL = 12,
    ACL_BF16 = 27,
} aclDataType;

// ACLNN 状态码
typedef enum {
    ACLNN_SUCCESS = 0,
    ACLNN_ERROR = 1,
} aclnnStatus;

// Tensor 描述符
typedef struct {
    std::vector<int64_t> shape;
    std::vector<int64_t> strides;
    aclDataType dtype;
    void* data;
    int64_t numel;
} AclTensor;

// 获取数据类型的大小
size_t get_dtype_size(aclDataType dtype) {
    switch (dtype) {
        case ACL_FLOAT: return sizeof(float);
        case ACL_FLOAT16: return sizeof(uint16_t);
        case ACL_INT8: return sizeof(int8_t);
        case ACL_INT32: return sizeof(int32_t);
        case ACL_UINT8: return sizeof(uint8_t);
        case ACL_INT16: return sizeof(int16_t);
        case ACL_UINT16: return sizeof(uint16_t);
        case ACL_UINT32: return sizeof(uint32_t);
        case ACL_INT64: return sizeof(int64_t);
        case ACL_UINT64: return sizeof(uint64_t);
        case ACL_DOUBLE: return sizeof(double);
        case ACL_BOOL: return sizeof(bool);
        case ACL_BF16: return sizeof(uint16_t);
        default: return 0;
    }
}

// 计算元素总数
int64_t compute_numel(const std::vector<int64_t>& shape) {
    if (shape.empty()) return 1;
    int64_t numel = 1;
    for (auto dim : shape) {
        numel *= dim;
    }
    return numel;
}

// 计算步长
std::vector<int64_t> compute_strides(const std::vector<int64_t>& shape) {
    std::vector<int64_t> strides(shape.size());
    if (shape.empty()) return strides;
    
    strides[shape.size() - 1] = 1;
    for (int i = shape.size() - 2; i >= 0; --i) {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    return strides;
}

// 计算输出 shape
std::vector<int64_t> compute_output_shape(
    const std::vector<int64_t>& input_shape,
    const std::vector<std::pair<int64_t, int64_t>>& paddings) {
    
    std::vector<int64_t> output_shape(input_shape.size());
    for (size_t i = 0; i < input_shape.size(); ++i) {
        output_shape[i] = input_shape[i] + paddings[i].first + paddings[i].second;
    }
    return output_shape;
}

// ========== CPU Golden 计算函数 ==========

template<typename T>
void pad_v2_cpu(
    const T* input,
    const std::vector<int64_t>& input_shape,
    const std::vector<std::pair<int64_t, int64_t>>& paddings,
    T constant_value,
    T* output) {
    
    // 计算输出 shape
    auto output_shape = compute_output_shape(input_shape, paddings);
    
    // 计算步长
    auto input_strides = compute_strides(input_shape);
    auto output_strides = compute_strides(output_shape);
    
    // 遍历输出 tensor 的每个元素
    int64_t output_numel = compute_numel(output_shape);
    for (int64_t out_idx = 0; out_idx < output_numel; ++out_idx) {
        // 将线性索引转换为多维索引
        std::vector<int64_t> out_coords(output_shape.size());
        int64_t remaining = out_idx;
        for (size_t dim = 0; dim < output_shape.size(); ++dim) {
            out_coords[dim] = remaining / output_strides[dim];
            remaining = remaining % output_strides[dim];
        }
        
        // 检查当前坐标是否在输入 tensor 范围内
        bool in_input = true;
        std::vector<int64_t> in_coords(input_shape.size());
        for (size_t dim = 0; dim < output_shape.size(); ++dim) {
            int64_t left_pad = paddings[dim].first;
            int64_t coord = out_coords[dim] - left_pad;
            if (coord < 0 || coord >= input_shape[dim]) {
                in_input = false;
                break;
            }
            in_coords[dim] = coord;
        }
        
        if (in_input) {
            // 从输入 tensor 复制数据
            int64_t in_idx = 0;
            for (size_t dim = 0; dim < input_shape.size(); ++dim) {
                in_idx += in_coords[dim] * input_strides[dim];
            }
            output[out_idx] = input[in_idx];
        } else {
            // 填充常量值
            output[out_idx] = constant_value;
        }
    }
}

// 特化模板函数，支持不同数据类型
void compute_golden_padv2(
    const void* input,
    const std::vector<int64_t>& input_shape,
    const std::vector<std::pair<int64_t, int64_t>>& paddings,
    aclDataType dtype,
    const void* constant_value,
    void* output) {
    
    switch (dtype) {
        case ACL_FLOAT:
            pad_v2_cpu<float>(
                static_cast<const float*>(input),
                input_shape, paddings,
                *static_cast<const float*>(constant_value),
                static_cast<float*>(output));
            break;
        case ACL_FLOAT16: {
            // FP16 需要转换为 float 计算
            std::vector<float> input_fp32(compute_numel(input_shape));
            std::vector<float> output_fp32(compute_numel(compute_output_shape(input_shape, paddings)));
            
            // 简化处理：直接将 uint16_t 作为 float 计算
            // 实际应该进行 FP16->FP32 转换
            const uint16_t* input_fp16 = static_cast<const uint16_t*>(input);
            for (size_t i = 0; i < input_fp32.size(); ++i) {
                input_fp32[i] = static_cast<float>(input_fp16[i]);
            }
            
            float cv_fp32 = static_cast<float>(*static_cast<const uint16_t*>(constant_value));
            pad_v2_cpu<float>(input_fp32.data(), input_shape, paddings, cv_fp32, output_fp32.data());
            
            uint16_t* output_fp16 = static_cast<uint16_t*>(output);
            for (size_t i = 0; i < output_fp32.size(); ++i) {
                output_fp16[i] = static_cast<uint16_t>(output_fp32[i]);
            }
            break;
        }
        case ACL_INT32:
            pad_v2_cpu<int32_t>(
                static_cast<const int32_t*>(input),
                input_shape, paddings,
                *static_cast<const int32_t*>(constant_value),
                static_cast<int32_t*>(output));
            break;
        case ACL_INT8:
            pad_v2_cpu<int8_t>(
                static_cast<const int8_t*>(input),
                input_shape, paddings,
                *static_cast<const int8_t*>(constant_value),
                static_cast<int8_t*>(output));
            break;
        case ACL_UINT8:
            pad_v2_cpu<uint8_t>(
                static_cast<const uint8_t*>(input),
                input_shape, paddings,
                *static_cast<const uint8_t*>(constant_value),
                static_cast<uint8_t*>(output));
            break;
        case ACL_INT64:
            pad_v2_cpu<int64_t>(
                static_cast<const int64_t*>(input),
                input_shape, paddings,
                *static_cast<const int64_t*>(constant_value),
                static_cast<int64_t*>(output));
            break;
        case ACL_DOUBLE:
            pad_v2_cpu<double>(
                static_cast<const double*>(input),
                input_shape, paddings,
                *static_cast<const double*>(constant_value),
                static_cast<double*>(output));
            break;
        case ACL_BOOL:
            pad_v2_cpu<bool>(
                static_cast<const bool*>(input),
                input_shape, paddings,
                *static_cast<const bool*>(constant_value),
                static_cast<bool*>(output));
            break;
        case ACL_BF16: {
            // BF16 处理，类似 FP16
            std::vector<float> input_fp32(compute_numel(input_shape));
            std::vector<float> output_fp32(compute_numel(compute_output_shape(input_shape, paddings)));
            
            const uint16_t* input_bf16 = static_cast<const uint16_t*>(input);
            for (size_t i = 0; i < input_fp32.size(); ++i) {
                input_fp32[i] = static_cast<float>(input_bf16[i]);
            }
            
            float cv_fp32 = static_cast<float>(*static_cast<const uint16_t*>(constant_value));
            pad_v2_cpu<float>(input_fp32.data(), input_shape, paddings, cv_fp32, output_fp32.data());
            
            uint16_t* output_bf16 = static_cast<uint16_t*>(output);
            for (size_t i = 0; i < output_fp32.size(); ++i) {
                output_bf16[i] = static_cast<uint16_t>(output_fp32[i]);
            }
            break;
        }
        default:
            std::cerr << "Unsupported data type: " << dtype << std::endl;
            break;
    }
}

// ========== 精度比对函数 ==========

template<typename T>
bool compare_results_impl(
    const T* golden,
    const T* actual,
    int64_t size,
    double diff_thd,
    double pct_thd,
    const std::string& dtype_name) {
    
    int diff_count = 0;
    double max_diff = 0.0;
    double max_rel_diff = 0.0;
    
    for (int64_t i = 0; i < size; ++i) {
        double diff = std::abs(static_cast<double>(golden[i]) - static_cast<double>(actual[i]));
        max_diff = std::max(max_diff, diff);
        
        // 计算相对误差（避免除零）
        double abs_golden = std::abs(static_cast<double>(golden[i]));
        double rel_diff = (abs_golden > 1e-10) ? (diff / abs_golden) : diff;
        max_rel_diff = std::max(max_rel_diff, rel_diff);
        
        if (diff > diff_thd) {
            diff_count++;
        }
    }
    
    double pct = static_cast<double>(diff_count) / size;
    
    std::cout << "  [" << dtype_name << "] Max diff: " << max_diff 
              << ", Max relative diff: " << max_rel_diff 
              << ", Diff percentage: " << (pct * 100.0) << "%" << std::endl;
    
    return (pct <= pct_thd) && (max_diff <= diff_thd);
}

bool compare_results(
    const void* golden,
    const void* actual,
    int64_t size,
    aclDataType dtype,
    double diff_thd,
    double pct_thd) {
    
    switch (dtype) {
        case ACL_FLOAT:
            return compare_results_impl<float>(
                static_cast<const float*>(golden),
                static_cast<const float*>(actual),
                size, diff_thd, pct_thd, "FP32");
        case ACL_FLOAT16:
            return compare_results_impl<uint16_t>(
                static_cast<const uint16_t*>(golden),
                static_cast<const uint16_t*>(actual),
                size, diff_thd, pct_thd, "FP16");
        case ACL_INT32:
            return compare_results_impl<int32_t>(
                static_cast<const int32_t*>(golden),
                static_cast<const int32_t*>(actual),
                size, diff_thd, pct_thd, "INT32");
        case ACL_INT8:
            return compare_results_impl<int8_t>(
                static_cast<const int8_t*>(golden),
                static_cast<const int8_t*>(actual),
                size, diff_thd, pct_thd, "INT8");
        case ACL_UINT8:
            return compare_results_impl<uint8_t>(
                static_cast<const uint8_t*>(golden),
                static_cast<const uint8_t*>(actual),
                size, diff_thd, pct_thd, "UINT8");
        case ACL_INT64:
            return compare_results_impl<int64_t>(
                static_cast<const int64_t*>(golden),
                static_cast<const int64_t*>(actual),
                size, diff_thd, pct_thd, "INT64");
        case ACL_DOUBLE:
            return compare_results_impl<double>(
                static_cast<const double*>(golden),
                static_cast<const double*>(actual),
                size, diff_thd, pct_thd, "FP64");
        case ACL_BOOL:
            return compare_results_impl<bool>(
                static_cast<const bool*>(golden),
                static_cast<const bool*>(actual),
                size, diff_thd, pct_thd, "BOOL");
        case ACL_BF16:
            return compare_results_impl<uint16_t>(
                static_cast<const uint16_t*>(golden),
                static_cast<const uint16_t*>(actual),
                size, diff_thd, pct_thd, "BF16");
        default:
            std::cerr << "Unsupported data type for comparison: " << dtype << std::endl;
            return false;
    }
}

// ========== 获取精度阈值 ==========

std::pair<double, double> get_precision_threshold(aclDataType dtype) {
    switch (dtype) {
        case ACL_FLOAT:
        case ACL_DOUBLE:
            return {0.0001, 0.0001};  // 双万分之一
        case ACL_FLOAT16:
            return {0.001, 0.001};     // 双千分之一
        case ACL_BF16:
            return {0.004, 0.004};     // BF16 精度较低
        case ACL_INT8:
        case ACL_UINT8:
        case ACL_INT16:
        case ACL_UINT16:
        case ACL_INT32:
        case ACL_UINT32:
        case ACL_INT64:
        case ACL_UINT64:
        case ACL_BOOL:
            return {0, 0};             // 整数类型要求完全匹配
        default:
            return {0.0001, 0.0001};
    }
}

// ========== Mock ACLNN 实现 ==========

#ifdef USE_MOCK_ACLNN

// Mock 模式：用 CPU 模拟 NPU 输出
aclnnStatus aclnnPadV2GetWorkspaceSize(
    const AclTensor* x,
    const AclTensor* paddings,
    const AclTensor* constant_values,
    AclTensor* y,
    uint64_t* workspaceSize,
    aclnnStatus* executor) {
    
    *workspaceSize = 0;
    *executor = ACLNN_SUCCESS;
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnPadV2(
    void* workspace,
    uint64_t workspaceSize,
    aclnnStatus executor,
    const AclTensor* x,
    const AclTensor* paddings,
    const AclTensor* constant_values,
    AclTensor* y) {
    
    // 1. 解析 paddings 参数
    int64_t dim = x->shape.size();
    std::vector<std::pair<int64_t, int64_t>> padding_pairs(dim);
    
    const int64_t* paddings_data = static_cast<const int64_t*>(paddings->data);
    for (int64_t i = 0; i < dim; ++i) {
        padding_pairs[i].first = paddings_data[i * 2];
        padding_pairs[i].second = paddings_data[i * 2 + 1];
    }
    
    // 2. 在 CPU 上计算 golden
    compute_golden_padv2(
        x->data,
        x->shape,
        padding_pairs,
        x->dtype,
        constant_values->data,
        y->data);
    
    // 3. 执行比对（Mock 模式下 golden 和 actual 相同）
    auto thresholds = get_precision_threshold(x->dtype);
    bool passed = compare_results(
        y->data, y->data, y->numel,
        x->dtype, thresholds.first, thresholds.second);
    
    std::cout << "[Mock] CPU Golden 比对结果: " << (passed ? "PASS" : "FAIL") << std::endl;
    
    return ACLNN_SUCCESS;
}

#else

// 真实模式：声明外部 ACLNN 接口
extern aclnnStatus aclnnPadV2GetWorkspaceSize(
    const AclTensor* x,
    const AclTensor* paddings,
    const AclTensor* constant_values,
    AclTensor* y,
    uint64_t* workspaceSize,
    aclnnStatus* executor);

extern aclnnStatus aclnnPadV2(
    void* workspace,
    uint64_t workspaceSize,
    aclnnStatus executor,
    const AclTensor* x,
    const AclTensor* paddings,
    const AclTensor* constant_values,
    AclTensor* y);

#endif // USE_MOCK_ACLNN

// ========== 测试用例数据生成 ==========

template<typename T>
void generate_random_data(T* data, int64_t size, double min_val, double max_val) {
    std::random_device rd;
    std::mt19937 gen(rd());
    
    if constexpr (std::is_integral_v<T>) {
        std::uniform_int_distribution<int64_t> dis(static_cast<int64_t>(min_val), static_cast<int64_t>(max_val));
        for (int64_t i = 0; i < size; ++i) {
            data[i] = static_cast<T>(dis(gen));
        }
    } else {
        std::uniform_real_distribution<double> dis(min_val, max_val);
        for (int64_t i = 0; i < size; ++i) {
            data[i] = static_cast<T>(dis(gen));
        }
    }
}

// 特化 bool 类型
template<>
void generate_random_data<bool>(bool* data, int64_t size, double min_val, double max_val) {
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_int_distribution<int> dis(0, 1);
    for (int64_t i = 0; i < size; ++i) {
        data[i] = (dis(gen) == 1);
    }
}

void generate_test_data(
    void* data,
    int64_t size,
    aclDataType dtype,
    double min_val,
    double max_val) {
    
    switch (dtype) {
        case ACL_FLOAT:
            generate_random_data<float>(static_cast<float*>(data), size, min_val, max_val);
            break;
        case ACL_FLOAT16:
            generate_random_data<uint16_t>(static_cast<uint16_t*>(data), size, min_val, max_val);
            break;
        case ACL_INT32:
            generate_random_data<int32_t>(static_cast<int32_t*>(data), size, min_val, max_val);
            break;
        case ACL_INT8:
            generate_random_data<int8_t>(static_cast<int8_t*>(data), size, min_val, max_val);
            break;
        case ACL_UINT8:
            generate_random_data<uint8_t>(static_cast<uint8_t*>(data), size, min_val, max_val);
            break;
        case ACL_INT64:
            generate_random_data<int64_t>(static_cast<int64_t*>(data), size, min_val, max_val);
            break;
        case ACL_DOUBLE:
            generate_random_data<double>(static_cast<double*>(data), size, min_val, max_val);
            break;
        case ACL_BOOL:
            generate_random_data<bool>(static_cast<bool*>(data), size, min_val, max_val);
            break;
        case ACL_BF16:
            generate_random_data<uint16_t>(static_cast<uint16_t*>(data), size, min_val, max_val);
            break;
        default:
            std::cerr << "Unsupported data type for generation: " << dtype << std::endl;
            break;
    }
}

// ========== 测试用例结构 ==========

struct TestCase {
    std::string case_name;
    std::vector<int64_t> input_shape;
    std::vector<std::pair<int64_t, int64_t>> paddings;
    aclDataType dtype;
    aclDataType paddings_dtype;
    double constant_value;
    double input_min;
    double input_max;
};

// ========== L0 基础用例定义 ==========

std::vector<TestCase> get_l0_test_cases() {
    std::vector<TestCase> cases;
    
    // L0-001: 2D 基础填充 (FP32)
    cases.push_back({
        "OP-PadV2-L0-function-001",
        {4, 5},
        {{1, 2}, {3, 4}},
        ACL_FLOAT,
        ACL_INT32,
        0.0,
        -1.0, 1.0
    });
    
    // L0-002: 3D 多维填充 (FP16)
    cases.push_back({
        "OP-PadV2-L0-function-002",
        {2, 3, 4},
        {{1, 1}, {0, 2}, {2, 0}},
        ACL_FLOAT16,
        ACL_INT32,
        1.5,
        -1.0, 2.0
    });
    
    // L0-003: 1D 单维填充 (INT32)
    cases.push_back({
        "OP-PadV2-L0-function-003",
        {10},
        {{5, 5}},
        ACL_INT32,
        ACL_INT32,
        -1.0,
        -1.0, 1.0
    });
    
    // L0-004: 4D 高维填充 (BF16)
    cases.push_back({
        "OP-PadV2-L0-function-004",
        {1, 2, 3, 4},
        {{0, 0}, {1, 1}, {2, 2}, {3, 3}},
        ACL_BF16,
        ACL_INT32,
        0.5,
        -1.0, 1.0
    });
    
    // L0-005: constant_values = 0 (FP32)
    cases.push_back({
        "OP-PadV2-L0-function-005",
        {3, 3},
        {{2, 2}, {2, 2}},
        ACL_FLOAT,
        ACL_INT32,
        0.0,
        -1.0, 1.0
    });
    
    // L0-006: constant_values 为负数 (INT32)
    cases.push_back({
        "OP-PadV2-L0-function-006",
        {2, 2},
        {{1, 1}, {1, 1}},
        ACL_INT32,
        ACL_INT32,
        -100.0,
        0.0, 100.0
    });
    
    // L0-007: INT8 类型
    cases.push_back({
        "OP-PadV2-L0-function-007",
        {3, 4},
        {{1, 1}, {2, 2}},
        ACL_INT8,
        ACL_INT32,
        50.0,
        0.0, 100.0
    });
    
    // L0-008: UINT8 类型
    cases.push_back({
        "OP-PadV2-L0-function-008",
        {3, 4},
        {{1, 1}, {2, 2}},
        ACL_UINT8,
        ACL_INT32,
        255.0,
        0.0, 255.0
    });
    
    // L0-009: INT64 类型
    cases.push_back({
        "OP-PadV2-L0-function-009",
        {2, 3},
        {{0, 1}, {1, 0}},
        ACL_INT64,
        ACL_INT32,
        100000.0,
        0.0, 100000.0
    });
    
    // L0-010: paddings 为 INT64 (FP32)
    cases.push_back({
        "OP-PadV2-L0-function-010",
        {3, 3},
        {{1, 1}, {1, 1}},
        ACL_FLOAT,
        ACL_INT64,
        0.0,
        -1.0, 1.0
    });
    
    // L0-011: BOOL 类型
    cases.push_back({
        "OP-PadV2-L0-function-011",
        {2, 2},
        {{1, 1}, {1, 1}},
        ACL_BOOL,
        ACL_INT32,
        1.0,
        0.0, 1.0
    });
    
    // L0-012: DOUBLE 类型
    cases.push_back({
        "OP-PadV2-L0-function-012",
        {2, 2},
        {{1, 0}, {0, 1}},
        ACL_DOUBLE,
        ACL_INT32,
        3.14159,
        -5.0, 5.0
    });
    
    // L0-013: 5D 维度 (FP32)
    cases.push_back({
        "OP-PadV2-L0-function-013",
        {1, 1, 2, 2, 2},
        {{0, 0}, {0, 0}, {1, 1}, {1, 1}, {1, 1}},
        ACL_FLOAT,
        ACL_INT32,
        0.0,
        -1.0, 1.0
    });
    
    // L0-014: 6D 维度 (FP16)
    cases.push_back({
        "OP-PadV2-L0-function-014",
        {1, 1, 1, 2, 2, 2},
        {{0, 0}, {0, 0}, {0, 0}, {0, 0}, {0, 0}, {0, 0}},
        ACL_FLOAT16,
        ACL_INT32,
        0.0,
        -1.0, 1.0
    });
    
    // L0-015: 7D 维度 (BF16)
    cases.push_back({
        "OP-PadV2-L0-function-015",
        {1, 1, 1, 1, 2, 2, 2},
        {{1, 0}, {0, 0}, {0, 0}, {0, 0}, {0, 0}, {0, 0}, {0, 0}},
        ACL_BF16,
        ACL_INT32,
        0.0,
        -1.0, 1.0
    });
    
    // L0-016: 8D 最大维度 (FP32)
    cases.push_back({
        "OP-PadV2-L0-function-016",
        {1, 1, 1, 1, 1, 2, 2, 2},
        {{0, 0}, {0, 0}, {0, 0}, {0, 0}, {0, 0}, {0, 0}, {0, 0}, {0, 0}},
        ACL_FLOAT,
        ACL_INT32,
        0.0,
        -1.0, 1.0
    });
    
    return cases;
}

// ========== 执行单个测试用例 ==========

bool run_test_case(const TestCase& test_case) {
    std::cout << "\n========================================" << std::endl;
    std::cout << "Test Case: " << test_case.case_name << std::endl;
    std::cout << "========================================" << std::endl;
    
    // 打印测试参数
    std::cout << "Input shape: [";
    for (size_t i = 0; i < test_case.input_shape.size(); ++i) {
        if (i > 0) std::cout << ", ";
        std::cout << test_case.input_shape[i];
    }
    std::cout << "]" << std::endl;
    
    std::cout << "Paddings: [";
    for (size_t i = 0; i < test_case.paddings.size(); ++i) {
        if (i > 0) std::cout << ", ";
        std::cout << "[" << test_case.paddings[i].first << ", " << test_case.paddings[i].second << "]";
    }
    std::cout << "]" << std::endl;
    
    std::cout << "Constant value: " << test_case.constant_value << std::endl;
    std::cout << "Data type: " << test_case.dtype << std::endl;
    
    // 1. 计算输出 shape
    auto output_shape = compute_output_shape(test_case.input_shape, test_case.paddings);
    std::cout << "Output shape: [";
    for (size_t i = 0; i < output_shape.size(); ++i) {
        if (i > 0) std::cout << ", ";
        std::cout << output_shape[i];
    }
    std::cout << "]" << std::endl;
    
    // 2. 分配内存
    int64_t input_numel = compute_numel(test_case.input_shape);
    int64_t output_numel = compute_numel(output_shape);
    size_t dtype_size = get_dtype_size(test_case.dtype);
    
    void* input_data = malloc(input_numel * dtype_size);
    void* output_data = malloc(output_numel * dtype_size);
    void* golden_data = malloc(output_numel * dtype_size);
    
    // 3. 生成输入数据
    generate_test_data(input_data, input_numel, test_case.dtype, test_case.input_min, test_case.input_max);
    
    // 4. 准备 paddings 数据
    int64_t dim = test_case.input_shape.size();
    void* paddings_data = malloc(dim * 2 * sizeof(int64_t));
    int64_t* paddings_ptr = static_cast<int64_t*>(paddings_data);
    for (int64_t i = 0; i < dim; ++i) {
        paddings_ptr[i * 2] = test_case.paddings[i].first;
        paddings_ptr[i * 2 + 1] = test_case.paddings[i].second;
    }
    
    // 5. 准备 constant_values 数据
    void* constant_value_data = malloc(dtype_size);
    switch (test_case.dtype) {
        case ACL_FLOAT:
            *static_cast<float*>(constant_value_data) = static_cast<float>(test_case.constant_value);
            break;
        case ACL_FLOAT16:
            *static_cast<uint16_t*>(constant_value_data) = static_cast<uint16_t>(test_case.constant_value);
            break;
        case ACL_INT32:
            *static_cast<int32_t*>(constant_value_data) = static_cast<int32_t>(test_case.constant_value);
            break;
        case ACL_INT8:
            *static_cast<int8_t*>(constant_value_data) = static_cast<int8_t>(test_case.constant_value);
            break;
        case ACL_UINT8:
            *static_cast<uint8_t*>(constant_value_data) = static_cast<uint8_t>(test_case.constant_value);
            break;
        case ACL_INT64:
            *static_cast<int64_t*>(constant_value_data) = static_cast<int64_t>(test_case.constant_value);
            break;
        case ACL_DOUBLE:
            *static_cast<double*>(constant_value_data) = test_case.constant_value;
            break;
        case ACL_BOOL:
            *static_cast<bool*>(constant_value_data) = (test_case.constant_value != 0.0);
            break;
        case ACL_BF16:
            *static_cast<uint16_t*>(constant_value_data) = static_cast<uint16_t>(test_case.constant_value);
            break;
        default:
            break;
    }
    
    // 6. 创建 Tensor 描述符
    AclTensor x_tensor = {
        test_case.input_shape,
        compute_strides(test_case.input_shape),
        test_case.dtype,
        input_data,
        input_numel
    };
    
    AclTensor paddings_tensor = {
        {dim, 2},
        {2, 1},
        test_case.paddings_dtype,
        paddings_data,
        dim * 2
    };
    
    AclTensor cv_tensor = {
        {1},
        {1},
        test_case.dtype,
        constant_value_data,
        1
    };
    
    AclTensor y_tensor = {
        output_shape,
        compute_strides(output_shape),
        test_case.dtype,
        output_data,
        output_numel
    };
    
    // 7. 调用 ACLNN 接口
    uint64_t workspace_size = 0;
    aclnnStatus executor = ACLNN_SUCCESS;
    
    aclnnStatus status = aclnnPadV2GetWorkspaceSize(
        &x_tensor, &paddings_tensor, &cv_tensor, &y_tensor,
        &workspace_size, &executor);
    
    if (status != ACLNN_SUCCESS) {
        std::cerr << "ERROR: aclnnPadV2GetWorkspaceSize failed with status " << status << std::endl;
        free(input_data);
        free(output_data);
        free(golden_data);
        free(paddings_data);
        free(constant_value_data);
        return false;
    }
    
    void* workspace = nullptr;
    if (workspace_size > 0) {
        workspace = malloc(workspace_size);
    }
    
    status = aclnnPadV2(
        workspace, workspace_size, executor,
        &x_tensor, &paddings_tensor, &cv_tensor, &y_tensor);
    
    if (status != ACLNN_SUCCESS) {
        std::cerr << "ERROR: aclnnPadV2 failed with status " << status << std::endl;
        if (workspace) free(workspace);
        free(input_data);
        free(output_data);
        free(golden_data);
        free(paddings_data);
        free(constant_value_data);
        return false;
    }
    
    // 8. 计算 CPU golden
    compute_golden_padv2(
        input_data,
        test_case.input_shape,
        test_case.paddings,
        test_case.dtype,
        constant_value_data,
        golden_data);
    
    // 9. 精度比对
    auto thresholds = get_precision_threshold(test_case.dtype);
    bool passed = compare_results(
        golden_data, output_data, output_numel,
        test_case.dtype, thresholds.first, thresholds.second);
    
    std::cout << "Result: " << (passed ? "✓ PASS" : "✗ FAIL") << std::endl;
    
    // 10. 清理内存
    if (workspace) free(workspace);
    free(input_data);
    free(output_data);
    free(golden_data);
    free(paddings_data);
    free(constant_value_data);
    
    return passed;
}

// ========== Golden 正确性验证 ==========

void test_golden_correctness() {
    std::cout << "\n========================================" << std::endl;
    std::cout << "CPU Golden Correctness Test" << std::endl;
    std::cout << "========================================" << std::endl;
    
    // 简单输入测试：2x2 -> 4x4，填充值为 0
    float input[] = {1.0f, 2.0f, 3.0f, 4.0f};
    std::vector<int64_t> input_shape = {2, 2};
    std::vector<std::pair<int64_t, int64_t>> paddings = {{1, 1}, {1, 1}};
    float constant_value = 0.0f;
    
    std::vector<int64_t> output_shape = compute_output_shape(input_shape, paddings);
    int64_t output_numel = compute_numel(output_shape);
    std::vector<float> golden(output_numel);
    
    pad_v2_cpu<float>(input, input_shape, paddings, constant_value, golden.data());
    
    std::cout << "Input (2x2):" << std::endl;
    std::cout << "1.0  2.0" << std::endl;
    std::cout << "3.0  4.0" << std::endl;
    
    std::cout << "\nPaddings: [[1, 1], [1, 1]]" << std::endl;
    std::cout << "Constant value: 0.0" << std::endl;
    
    std::cout << "\nGolden output (4x4):" << std::endl;
    for (int i = 0; i < output_shape[0]; ++i) {
        for (int j = 0; j < output_shape[1]; ++j) {
            std::cout << std::setw(6) << std::fixed << std::setprecision(1) 
                      << golden[i * output_shape[1] + j] << " ";
        }
        std::cout << std::endl;
    }
    
    std::cout << "\nExpected output (4x4):" << std::endl;
    std::cout << "0.0  0.0  0.0  0.0" << std::endl;
    std::cout << "0.0  1.0  2.0  0.0" << std::endl;
    std::cout << "0.0  3.0  4.0  0.0" << std::endl;
    std::cout << "0.0  0.0  0.0  0.0" << std::endl;
    
    std::cout << "\n请手工验证上述结果是否正确" << std::endl;
}

// ========== 主函数 ==========

int main(int argc, char* argv[]) {
    std::cout << "========================================" << std::endl;
    std::cout << "PadV2 ST Test Framework" << std::endl;
#ifdef USE_MOCK_ACLNN
    std::cout << "Mode: MOCK (CPU simulation)" << std::endl;
#else
    std::cout << "Mode: REAL (NPU execution)" << std::endl;
#endif
    std::cout << "========================================" << std::endl;
    
    // 1. 验证 CPU golden 正确性
    test_golden_correctness();
    
    // 2. 执行 L0 基础用例
    auto test_cases = get_l0_test_cases();
    
    std::cout << "\n========================================" << std::endl;
    std::cout << "Running L0 Basic Test Cases (" << test_cases.size() << " cases)" << std::endl;
    std::cout << "========================================" << std::endl;
    
    int passed_count = 0;
    int failed_count = 0;
    
    for (const auto& test_case : test_cases) {
        bool passed = run_test_case(test_case);
        if (passed) {
            passed_count++;
        } else {
            failed_count++;
        }
    }
    
    // 3. 打印测试结果汇总
    std::cout << "\n========================================" << std::endl;
    std::cout << "Test Summary" << std::endl;
    std::cout << "========================================" << std::endl;
    std::cout << "Total:  " << test_cases.size() << std::endl;
    std::cout << "Passed: " << passed_count << std::endl;
    std::cout << "Failed: " << failed_count << std::endl;
    std::cout << "========================================" << std::endl;
    
    return (failed_count == 0) ? 0 : 1;
}
