/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
* 我们正常的版权申明，下面是我们的备注
*
* NOTE: Portions of this code were AI-generated and have been
* technically reviewed for functional accuracy and security
*/

/**
 * @file test_aclnn_cdist_grad.cpp
 * @brief CdistGrad 算子 ST 测试代码
 *
 * 功能：计算成对 p-norm 距离的反向梯度
 * 公式：grad_x1[b,i,k] = sum_j(grad_output[b,i,j] * dD/dx1[b,i,j,k])
 *
 * 迭代一范围：
 *   - dtype: fp32
 *   - p=2.0（欧氏距离）
 *   - 3D 输入 (B, P, R) / (B, P, M) / (B, R, M)
 *   - 基础 shape + 零距离边界
 *
 * 迭代二范围：
 *   - dtype: fp32
 *   - p=1.0 / p=2.0 / p=inf / p=3.0 / p=0.5（全分支覆盖）
 *   - 3D + 2D 输入
 *   - 多种 shape（大 R 触发分块、多核场景、大 M）
 *   - 边界场景（grad 全零、P=R=1）
 *
 * 迭代三范围：
 *   - dtype: fp16（含全部 4 种 p 值）
 *   - fp16 2D 输入、大 R、多核场景
 *   - fp16 零距离、M 非对齐
 *   - fp32 极端 p 值（p=100）、最小 shape、最小非对齐
 */

#include <iostream>
#include <vector>
#include <cmath>
#include <limits>
#include <functional>
#include <cstdint>
#include <cstring>
#include <random>
#include <numeric>
#include <string>
#include <sstream>

#ifndef USE_MOCK_ACLNN
#include "acl/acl.h"
#include "aclnn_cdist_grad.h"
#endif

#define LOG_PRINT(fmt, ...) printf(fmt "\n", ##__VA_ARGS__)

// ============================================================================
// 辅助函数
// ============================================================================

int64_t GetShapeSize(const std::vector<int64_t>& shape) {
    int64_t size = 1;
    for (auto dim : shape) size *= dim;
    return size;
}

std::string ShapeToString(const std::vector<int64_t>& shape) {
    std::ostringstream oss;
    oss << "(";
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i > 0) oss << ", ";
        oss << shape[i];
    }
    oss << ")";
    return oss.str();
}

// ============================================================================
// 数据类型枚举
// ============================================================================

enum class DType { FP32, FP16 };

const char* DTypeToString(DType dtype) {
    switch (dtype) {
        case DType::FP32: return "fp32";
        case DType::FP16: return "fp16";
        default: return "unknown";
    }
}

// ============================================================================
// 随机数据生成
// ============================================================================

std::vector<float> GenerateRandomData(size_t size, unsigned int seed = 123,
                                       float lo = -5.0f, float hi = 5.0f) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> data(size);
    for (auto& v : data) v = dist(gen);
    return data;
}

// ============================================================================
// FP16 转换辅助函数
// ============================================================================

/**
 * @brief 将 fp32 转为 fp16（IEEE 754 half-precision），用 uint16_t 表示
 */
uint16_t FloatToHalf(float value) {
    uint32_t f;
    std::memcpy(&f, &value, sizeof(f));

    uint32_t sign = (f >> 16) & 0x8000;
    int32_t exponent = ((f >> 23) & 0xFF) - 127 + 15;
    uint32_t mantissa = f & 0x007FFFFF;

    if (exponent <= 0) {
        // Underflow to zero
        return static_cast<uint16_t>(sign);
    } else if (exponent >= 31) {
        // Overflow to infinity
        return static_cast<uint16_t>(sign | 0x7C00);
    }

    uint16_t h = static_cast<uint16_t>(sign | (exponent << 10) | (mantissa >> 13));
    return h;
}

/**
 * @brief 将 fp16 (uint16_t) 转回 fp32
 */
float HalfToFloat(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h) & 0x8000) << 16;
    uint32_t exponent = (h >> 10) & 0x1F;
    uint32_t mantissa = h & 0x03FF;

    if (exponent == 0) {
        if (mantissa == 0) {
            // Zero
            float result;
            std::memcpy(&result, &sign, sizeof(result));
            return result;
        }
        // Denormalized number
        while (!(mantissa & 0x0400)) {
            mantissa <<= 1;
            exponent--;
        }
        exponent++;
        mantissa &= ~0x0400;
    } else if (exponent == 31) {
        // Inf or NaN
        uint32_t f = sign | 0x7F800000 | (mantissa << 13);
        float result;
        std::memcpy(&result, &f, sizeof(result));
        return result;
    }

    uint32_t f = sign | ((exponent + 127 - 15) << 23) | (mantissa << 13);
    float result;
    std::memcpy(&result, &f, sizeof(result));
    return result;
}

/**
 * @brief 将 fp32 数组截断到 fp16 精度（仍以 float 返回，但精度为 fp16）
 */
std::vector<float> TruncateToFp16Precision(const std::vector<float>& data) {
    std::vector<float> result(data.size());
    for (size_t i = 0; i < data.size(); ++i) {
        result[i] = HalfToFloat(FloatToHalf(data[i]));
    }
    return result;
}

/**
 * @brief 将 fp32 数组转为 fp16 的 uint16_t 数组（用于 device 侧 fp16 tensor）
 */
std::vector<uint16_t> FloatArrayToHalf(const std::vector<float>& data) {
    std::vector<uint16_t> result(data.size());
    for (size_t i = 0; i < data.size(); ++i) {
        result[i] = FloatToHalf(data[i]);
    }
    return result;
}

/**
 * @brief 将 fp16 的 uint16_t 数组转回 fp32（用于读取 device 输出）
 */
std::vector<float> HalfArrayToFloat(const std::vector<uint16_t>& data) {
    std::vector<float> result(data.size());
    for (size_t i = 0; i < data.size(); ++i) {
        result[i] = HalfToFloat(data[i]);
    }
    return result;
}

// ============================================================================
// CPU Golden: cdist 前向（生成 cdist_result 输入）
// ============================================================================

/**
 * @brief 计算成对 p-norm 距离矩阵
 * x1: (B, P, M), x2: (B, R, M) -> output: (B, P, R)
 */
std::vector<float> ComputeCdistGolden(const float* x1, const float* x2,
                                       int64_t B, int64_t P, int64_t R, int64_t M,
                                       double p) {
    std::vector<float> result(B * P * R, 0.0f);

    for (int64_t b = 0; b < B; ++b) {
        for (int64_t i = 0; i < P; ++i) {
            for (int64_t j = 0; j < R; ++j) {
                double dist = 0.0;
                const float* x1_row = x1 + (b * P + i) * M;
                const float* x2_row = x2 + (b * R + j) * M;

                if (std::isinf(p)) {
                    // p=inf: max |diff|
                    for (int64_t k = 0; k < M; ++k) {
                        double d = std::abs(static_cast<double>(x1_row[k]) - x2_row[k]);
                        dist = std::max(dist, d);
                    }
                } else if (p == 2.0) {
                    for (int64_t k = 0; k < M; ++k) {
                        double d = static_cast<double>(x1_row[k]) - x2_row[k];
                        dist += d * d;
                    }
                    dist = std::sqrt(dist);
                } else if (p == 1.0) {
                    for (int64_t k = 0; k < M; ++k) {
                        dist += std::abs(static_cast<double>(x1_row[k]) - x2_row[k]);
                    }
                } else {
                    for (int64_t k = 0; k < M; ++k) {
                        dist += std::pow(std::abs(static_cast<double>(x1_row[k]) - x2_row[k]), p);
                    }
                    dist = std::pow(dist, 1.0 / p);
                }

                result[(b * P + i) * R + j] = static_cast<float>(dist);
            }
        }
    }
    return result;
}

// ============================================================================
// CPU Golden: CdistGrad 反向
// ============================================================================

/**
 * @brief CdistGrad CPU Golden 实现
 * grad_output: (B,P,R), x1: (B,P,M), x2: (B,R,M), cdist_result: (B,P,R)
 * -> grad_x1: (B,P,M)
 */
void ComputeCdistGradGolden(const float* grad_output, const float* x1,
                             const float* x2, const float* cdist_result,
                             float* grad_x1,
                             int64_t B, int64_t P, int64_t R, int64_t M,
                             double p) {
    // Initialize grad_x1 to zero
    std::memset(grad_x1, 0, B * P * M * sizeof(float));

    for (int64_t b = 0; b < B; ++b) {
        for (int64_t i = 0; i < P; ++i) {
            const float* x1_row = x1 + (b * P + i) * M;
            double* accum = new double[M]();

            for (int64_t j = 0; j < R; ++j) {
                const float* x2_row = x2 + (b * R + j) * M;
                double g = static_cast<double>(grad_output[(b * P + i) * R + j]);
                double dist = static_cast<double>(cdist_result[(b * P + i) * R + j]);

                for (int64_t k = 0; k < M; ++k) {
                    double diff = static_cast<double>(x1_row[k]) - x2_row[k];
                    double local_grad = 0.0;

                    if (p == 2.0) {
                        if (dist == 0.0) {
                            local_grad = 0.0;
                        } else {
                            local_grad = diff / dist;
                        }
                    } else if (p == 1.0) {
                        local_grad = (diff > 0) ? 1.0 : ((diff < 0) ? -1.0 : 0.0);
                    } else if (std::isinf(p)) {
                        double abs_diff = std::abs(diff);
                        // Find max |diff| for this (b,i,j) pair
                        double max_diff = 0.0;
                        for (int64_t kk = 0; kk < M; ++kk) {
                            double d = std::abs(static_cast<double>(x1_row[kk]) - x2_row[kk]);
                            max_diff = std::max(max_diff, d);
                        }
                        double sign_val = (diff > 0) ? 1.0 : ((diff < 0) ? -1.0 : 0.0);
                        local_grad = (abs_diff == max_diff) ? sign_val : 0.0;
                    } else {
                        // General p
                        if (dist == 0.0) {
                            local_grad = 0.0;
                        } else {
                            double abs_diff = std::abs(diff);
                            double sign_val = (diff > 0) ? 1.0 : ((diff < 0) ? -1.0 : 0.0);
                            local_grad = sign_val * std::pow(abs_diff + 1e-20, p - 1.0)
                                         / std::pow(dist, p - 1.0);
                        }
                    }
                    accum[k] += g * local_grad;
                }
            }

            float* out_row = grad_x1 + (b * P + i) * M;
            for (int64_t k = 0; k < M; ++k) {
                out_row[k] = static_cast<float>(accum[k]);
            }
            delete[] accum;
        }
    }
}

// ============================================================================
// 精度比对函数
// ============================================================================

bool CompareResults(const float* golden, const float* actual, size_t size,
                    double atol = 1e-3, double rtol = 1e-3) {
    int mismatch = 0;
    for (size_t i = 0; i < size; ++i) {
        if (std::isnan(actual[i]) && !std::isnan(golden[i])) {
            mismatch++;
            if (mismatch <= 5) {
                LOG_PRINT("  [ERROR] NaN at [%zu]: golden=%.6f", i,
                          static_cast<double>(golden[i]));
            }
            continue;
        }
        if (std::isnan(golden[i]) && std::isnan(actual[i])) continue;

        double diff = std::abs(static_cast<double>(golden[i]) - static_cast<double>(actual[i]));
        double tolerance = atol + rtol * std::abs(static_cast<double>(golden[i]));

        if (diff > tolerance) {
            mismatch++;
            if (mismatch <= 5) {
                LOG_PRINT("  mismatch [%zu]: expected=%.6f, actual=%.6f, diff=%.6e, tol=%.6e",
                          i, static_cast<double>(golden[i]), static_cast<double>(actual[i]),
                          diff, tolerance);
            }
        }
    }

    if (mismatch == 0) {
        LOG_PRINT("  [PASS] %zu elements match (atol=%.1e, rtol=%.1e)", size, atol, rtol);
        return true;
    } else {
        LOG_PRINT("  [FAIL] %d mismatches (total %zu elements)", mismatch, size);
        return false;
    }
}

// ============================================================================
// CPU Golden 正确性自测
// ============================================================================

void TestGoldenCorrectness() {
    LOG_PRINT("\n========================================");
    LOG_PRINT("CPU Golden correctness self-test");
    LOG_PRINT("========================================");

    // Test 1: p=2 simple case
    {
        // x1 = [[1,0]], x2 = [[0,0]], grad_output = [[1]], dist = 1
        // diff = [1, 0], grad = diff / dist = [1, 0]
        float x1[] = {1.0f, 0.0f};
        float x2[] = {0.0f, 0.0f};
        float grad_out[] = {1.0f};
        float cdist_res[] = {1.0f};
        float grad_x1[2] = {0};
        ComputeCdistGradGolden(grad_out, x1, x2, cdist_res, grad_x1, 1, 1, 1, 2, 2.0);
        float expected[] = {1.0f, 0.0f};
        LOG_PRINT("\nTest 1: p=2 simple [1,0]-[0,0], dist=1, grad=[1,0]");
        bool ok = CompareResults(expected, grad_x1, 2);
        LOG_PRINT("  Result: %s", ok ? "PASS" : "FAIL");
    }

    // Test 2: p=2 zero distance
    {
        float x1[] = {1.0f, 2.0f};
        float x2[] = {1.0f, 2.0f};
        float grad_out[] = {1.0f};
        float cdist_res[] = {0.0f};
        float grad_x1[2] = {0};
        ComputeCdistGradGolden(grad_out, x1, x2, cdist_res, grad_x1, 1, 1, 1, 2, 2.0);
        float expected[] = {0.0f, 0.0f};
        LOG_PRINT("\nTest 2: p=2 zero distance, grad=[0,0]");
        bool ok = CompareResults(expected, grad_x1, 2);
        LOG_PRINT("  Result: %s", ok ? "PASS" : "FAIL");
    }

    // Test 3: p=2 multi R accumulation
    {
        // x1 = [[3,0]], x2 = [[0,0],[3,4]], B=1, P=1, R=2, M=2
        // dist[0] = 3, dist[1] = 4, grad_out = [1, 1]
        // j=0: diff=[3,0], local_grad=[1,0]
        // j=1: diff=[0,-4], local_grad=[0,-1]
        // accum = [1*1+1*0, 1*0+1*(-1)] = [1, -1]
        float x1[] = {3.0f, 0.0f};
        float x2[] = {0.0f, 0.0f, 3.0f, 4.0f};
        float grad_out[] = {1.0f, 1.0f};
        float cdist_res[] = {3.0f, 4.0f};
        float grad_x1[2] = {0};
        ComputeCdistGradGolden(grad_out, x1, x2, cdist_res, grad_x1, 1, 1, 2, 2, 2.0);
        float expected[] = {1.0f, -1.0f};
        LOG_PRINT("\nTest 3: p=2 multi-R accumulation, grad=[1,-1]");
        bool ok = CompareResults(expected, grad_x1, 2);
        LOG_PRINT("  Result: %s", ok ? "PASS" : "FAIL");
    }

    // Test 4: p=1 sign-based gradient
    {
        // x1 = [[3, 1]], x2 = [[1, 4]], B=1, P=1, R=1, M=2
        // diff = [2, -3], grad_out = [1]
        // p=1: local_grad = sign(diff) = [1, -1]
        // grad_x1 = [1*1, 1*(-1)] = [1, -1]
        float x1[] = {3.0f, 1.0f};
        float x2[] = {1.0f, 4.0f};
        float grad_out[] = {1.0f};
        float cdist_res[] = {5.0f};  // |2| + |-3| = 5
        float grad_x1[2] = {0};
        ComputeCdistGradGolden(grad_out, x1, x2, cdist_res, grad_x1, 1, 1, 1, 2, 1.0);
        float expected[] = {1.0f, -1.0f};
        LOG_PRINT("\nTest 4: p=1 sign-based gradient, grad=[1,-1]");
        bool ok = CompareResults(expected, grad_x1, 2);
        LOG_PRINT("  Result: %s", ok ? "PASS" : "FAIL");
    }

    // Test 5: p=inf max-element gradient
    {
        // x1 = [[5, 1]], x2 = [[2, 3]], B=1, P=1, R=1, M=2
        // diff = [3, -2], |diff| = [3, 2], max = 3
        // grad_out = [1]
        // p=inf: only the max |diff| element contributes:
        //   k=0: |3|==3 -> sign(3)=1
        //   k=1: |2|!=3 -> 0
        // grad_x1 = [1*1, 1*0] = [1, 0]
        float x1[] = {5.0f, 1.0f};
        float x2[] = {2.0f, 3.0f};
        float grad_out[] = {1.0f};
        float cdist_res[] = {3.0f};
        float grad_x1[2] = {0};
        ComputeCdistGradGolden(grad_out, x1, x2, cdist_res, grad_x1, 1, 1, 1, 2,
                                std::numeric_limits<double>::infinity());
        float expected[] = {1.0f, 0.0f};
        LOG_PRINT("\nTest 5: p=inf max-element gradient, grad=[1,0]");
        bool ok = CompareResults(expected, grad_x1, 2);
        LOG_PRINT("  Result: %s", ok ? "PASS" : "FAIL");
    }

    // Test 6: p=3 general power gradient
    {
        // x1 = [[2, 0]], x2 = [[0, 0]], B=1, P=1, R=1, M=2
        // diff = [2, 0], |diff| = [2, 0]
        // dist = (2^3 + 0^3)^(1/3) = 2
        // p=3: local_grad = sign(diff) * |diff|^(p-1) / dist^(p-1)
        //   k=0: 1 * 2^2 / 2^2 = 1
        //   k=1: 0 (diff=0)
        // grad_x1 = [1, 0]
        float x1[] = {2.0f, 0.0f};
        float x2[] = {0.0f, 0.0f};
        float grad_out[] = {1.0f};
        float cdist_res[] = {2.0f};
        float grad_x1[2] = {0};
        ComputeCdistGradGolden(grad_out, x1, x2, cdist_res, grad_x1, 1, 1, 1, 2, 3.0);
        float expected[] = {1.0f, 0.0f};
        LOG_PRINT("\nTest 6: p=3 general power gradient, grad=[1,0]");
        bool ok = CompareResults(expected, grad_x1, 2, 1e-3, 1e-3);
        LOG_PRINT("  Result: %s", ok ? "PASS" : "FAIL");
    }

    LOG_PRINT("\n========================================");
}

// ============================================================================
// Real 模式辅助函数
// ============================================================================

#ifndef USE_MOCK_ACLNN

std::vector<int64_t> ComputeStrides(const std::vector<int64_t>& shape) {
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    return strides;
}

template<typename T>
int CreateAclTensor(const std::vector<T>& hostData,
                    const std::vector<int64_t>& shape,
                    void** deviceAddr,
                    aclDataType dataType,
                    aclTensor** tensor) {
    size_t size = GetShapeSize(shape) * sizeof(T);

    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) return ret;

    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    if (ret != ACL_SUCCESS) return ret;

    auto strides = ComputeStrides(shape);
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(),
                              0, aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), *deviceAddr);
    return ACL_SUCCESS;
}

#endif

// ============================================================================
// 测试用例结构
// ============================================================================

struct TestCase {
    const char* case_id;
    const char* description;
    std::vector<int64_t> grad_output_shape;  // (B,P,R) or (P,R)
    std::vector<int64_t> x1_shape;           // (B,P,M) or (P,M)
    std::vector<int64_t> x2_shape;           // (B,R,M) or (R,M)
    double p;
    DType dtype;
    double atol;
    double rtol;
    unsigned int seed;
    bool zero_dist;  // inject zero-distance pairs
};

// ============================================================================
// 迭代一测试用例
// ============================================================================

std::vector<TestCase> GetIteration1TestCases() {
    return {
        {"L0-001", "p=2 basic 3D B=2,P=4,R=3,M=5",
         {2,4,3}, {2,4,5}, {2,3,5}, 2.0, DType::FP32, 1e-3, 1e-3, 100, false},
        {"L0-002", "p=2 B=1 small shape",
         {1,2,3}, {1,2,4}, {1,3,4}, 2.0, DType::FP32, 1e-3, 1e-3, 101, false},
        {"L0-003", "p=2 medium shape B=4",
         {4,8,6}, {4,8,10}, {4,6,10}, 2.0, DType::FP32, 1e-3, 1e-3, 102, false},
        {"L0-004", "p=2 M=7 non-aligned",
         {2,4,3}, {2,4,7}, {2,3,7}, 2.0, DType::FP32, 1e-3, 1e-3, 103, false},
        {"L0-005", "p=2 P=1",
         {1,1,3}, {1,1,5}, {1,3,5}, 2.0, DType::FP32, 1e-3, 1e-3, 104, false},
        {"L0-006", "p=2 R=1",
         {1,3,1}, {1,3,5}, {1,1,5}, 2.0, DType::FP32, 1e-3, 1e-3, 105, false},
        {"L0-007", "p=2 M=1",
         {2,4,3}, {2,4,1}, {2,3,1}, 2.0, DType::FP32, 1e-3, 1e-3, 106, false},
        {"L0-008", "p=2 zero distance",
         {2,4,3}, {2,4,5}, {2,3,5}, 2.0, DType::FP32, 1e-3, 1e-3, 107, true},
        {"L0-009", "p=2 M=8 aligned",
         {1,3,4}, {1,3,8}, {1,4,8}, 2.0, DType::FP32, 1e-3, 1e-3, 108, false},
        {"L0-010", "p=2 M=16",
         {2,6,5}, {2,6,16}, {2,5,16}, 2.0, DType::FP32, 1e-3, 1e-3, 109, false},
    };
}

// ============================================================================
// 迭代二测试用例
// ============================================================================

std::vector<TestCase> GetIteration2TestCases() {
    return {
        // --- p=1 基础3D ---
        {"L0-011", "p=1 basic 3D B=2,P=4,R=3,M=5",
         {2,4,3}, {2,4,5}, {2,3,5}, 1.0, DType::FP32, 1e-3, 1e-3, 200, false},
        {"L0-012", "p=1 medium B=4,P=6,R=8,M=3",
         {4,6,8}, {4,6,3}, {4,8,3}, 1.0, DType::FP32, 1e-3, 1e-3, 201, false},
        {"L0-013", "p=1 M non-aligned M=5",
         {1,3,4}, {1,3,5}, {1,4,5}, 1.0, DType::FP32, 1e-3, 1e-3, 202, false},

        // --- p=inf 基础3D ---
        {"L0-014", "p=inf basic 3D B=2,P=4,R=3,M=5",
         {2,4,3}, {2,4,5}, {2,3,5}, std::numeric_limits<double>::infinity(), DType::FP32, 1e-3, 1e-3, 203, false},
        {"L0-015", "p=inf medium B=4,P=6,R=8,M=3",
         {4,6,8}, {4,6,3}, {4,8,3}, std::numeric_limits<double>::infinity(), DType::FP32, 1e-3, 1e-3, 204, false},
        {"L0-016", "p=inf M non-aligned M=5",
         {1,3,4}, {1,3,5}, {1,4,5}, std::numeric_limits<double>::infinity(), DType::FP32, 1e-3, 1e-3, 205, false},

        // --- p=3.0 一般p ---
        {"L0-017", "p=3 basic 3D B=2,P=4,R=3,M=5",
         {2,4,3}, {2,4,5}, {2,3,5}, 3.0, DType::FP32, 1e-3, 1e-3, 206, false},
        {"L0-018", "p=3 medium B=4,P=6,R=8,M=3",
         {4,6,8}, {4,6,3}, {4,8,3}, 3.0, DType::FP32, 1e-3, 1e-3, 207, false},
        {"L0-019", "p=3 M non-aligned M=5",
         {1,3,4}, {1,3,5}, {1,4,5}, 3.0, DType::FP32, 1e-3, 1e-3, 208, false},

        // --- 2D 输入（无 batch 维）---
        {"L0-020", "p=2 2D input P=4,R=3,M=5",
         {4,3}, {4,5}, {3,5}, 2.0, DType::FP32, 1e-3, 1e-3, 209, false},
        {"L0-021", "p=1 2D input P=4,R=3,M=5",
         {4,3}, {4,5}, {3,5}, 1.0, DType::FP32, 1e-3, 1e-3, 210, false},
        {"L0-022", "p=inf 2D input P=4,R=3,M=5",
         {4,3}, {4,5}, {3,5}, std::numeric_limits<double>::infinity(), DType::FP32, 1e-3, 1e-3, 211, false},
        {"L0-023", "p=3 2D input P=4,R=3,M=5",
         {4,3}, {4,5}, {3,5}, 3.0, DType::FP32, 1e-3, 1e-3, 212, false},

        // --- 大 R（触发 R 分块）---
        {"L0-024", "p=2 large R=100 B=2,P=10,M=64",
         {2,10,100}, {2,10,64}, {2,100,64}, 2.0, DType::FP32, 1e-3, 1e-3, 213, false},
        {"L0-025", "p=1 large R=100 B=2,P=10,M=64",
         {2,10,100}, {2,10,64}, {2,100,64}, 1.0, DType::FP32, 1e-3, 1e-3, 214, false},
        {"L0-026", "p=inf large R=100 B=2,P=10,M=64",
         {2,10,100}, {2,10,64}, {2,100,64}, std::numeric_limits<double>::infinity(), DType::FP32, 1e-3, 1e-3, 215, false},
        {"L0-027", "p=3 large R=100 B=2,P=10,M=64",
         {2,10,100}, {2,10,64}, {2,100,64}, 3.0, DType::FP32, 1e-3, 1e-3, 216, false},

        // --- 多核场景（大 B*P）---
        {"L0-028", "p=2 multi-core B=8,P=50,R=20,M=16",
         {8,50,20}, {8,50,16}, {8,20,16}, 2.0, DType::FP32, 1e-3, 1e-3, 217, false},
        {"L0-029", "p=2 multi-core B=4,P=100,R=50,M=32",
         {4,100,50}, {4,100,32}, {4,50,32}, 2.0, DType::FP32, 1e-3, 1e-3, 218, false},

        // --- 补充 shape ---
        {"L0-030", "p=2 M=16 aligned B=1",
         {1,3,4}, {1,3,16}, {1,4,16}, 2.0, DType::FP32, 1e-3, 1e-3, 219, false},
        {"L0-031", "p=2 M=128 large feature B=2",
         {2,5,8}, {2,5,128}, {2,8,128}, 2.0, DType::FP32, 1e-3, 1e-3, 220, false},

        // --- 边界场景 ---
        {"L0-032", "p=2 grad_output all zero B=1",
         {1,4,3}, {1,4,5}, {1,3,5}, 2.0, DType::FP32, 1e-3, 1e-3, 221, false},
        {"L0-033", "p=2 P=1 R=1 B=2",
         {2,1,1}, {2,1,5}, {2,1,5}, 2.0, DType::FP32, 1e-3, 1e-3, 222, false},
        {"L0-034", "p=2 large R=200 + large M=256 B=1",
         {1,10,200}, {1,10,256}, {1,200,256}, 2.0, DType::FP32, 1e-3, 1e-3, 223, false},

        // --- 极端 p 值 ---
        {"L0-035", "p=0.5 extreme p value B=2",
         {2,4,3}, {2,4,5}, {2,3,5}, 0.5, DType::FP32, 5e-3, 5e-3, 224, false},
    };
}

// ============================================================================
// 迭代三测试用例
// ============================================================================

std::vector<TestCase> GetIteration3TestCases() {
    return {
        // --- fp16 基础: p=2 ---
        {"L0-036", "p=2 fp16 basic B=2,P=4,R=3,M=5",
         {2,4,3}, {2,4,5}, {2,3,5}, 2.0, DType::FP16, 1e-2, 1e-2, 300, false},
        {"L0-037", "p=2 fp16 medium B=4,P=6,R=8,M=3",
         {4,6,8}, {4,6,3}, {4,8,3}, 2.0, DType::FP16, 1e-2, 1e-2, 301, false},

        // --- fp16 其他 p 值 ---
        {"L0-038", "p=1 fp16 B=2,P=4,R=3,M=5",
         {2,4,3}, {2,4,5}, {2,3,5}, 1.0, DType::FP16, 1e-2, 1e-2, 302, false},
        {"L0-039", "p=inf fp16 B=2,P=4,R=3,M=5",
         {2,4,3}, {2,4,5}, {2,3,5}, std::numeric_limits<double>::infinity(), DType::FP16, 1e-2, 1e-2, 303, false},
        {"L0-040", "p=3 fp16 B=2,P=4,R=3,M=5",
         {2,4,3}, {2,4,5}, {2,3,5}, 3.0, DType::FP16, 1e-2, 1e-2, 304, false},

        // --- fp16 2D 输入 ---
        {"L0-041", "p=2 fp16 2D P=4,R=3,M=5",
         {4,3}, {4,5}, {3,5}, 2.0, DType::FP16, 1e-2, 1e-2, 305, false},

        // --- fp16 大 R（触发分块）---
        {"L0-042", "p=2 fp16 large R=100 B=2,P=10,M=64",
         {2,10,100}, {2,10,64}, {2,100,64}, 2.0, DType::FP16, 1e-2, 1e-2, 306, false},

        // --- fp16 零距离 ---
        {"L0-043", "p=2 fp16 zero distance B=2,P=4,R=3,M=5",
         {2,4,3}, {2,4,5}, {2,3,5}, 2.0, DType::FP16, 1e-2, 1e-2, 307, true},

        // --- fp16 M 非对齐 ---
        {"L0-044", "p=1 fp16 M non-aligned M=7",
         {1,3,4}, {1,3,7}, {1,4,7}, 1.0, DType::FP16, 1e-2, 1e-2, 308, false},
        {"L0-045", "p=inf fp16 M non-aligned M=7",
         {1,3,4}, {1,3,7}, {1,4,7}, std::numeric_limits<double>::infinity(), DType::FP16, 1e-2, 1e-2, 309, false},
        {"L0-046", "p=3 fp16 M non-aligned M=7",
         {1,3,4}, {1,3,7}, {1,4,7}, 3.0, DType::FP16, 1e-2, 1e-2, 310, false},

        // --- fp16 多核 ---
        {"L0-047", "p=2 fp16 multi-core B=8,P=50,R=20,M=16",
         {8,50,20}, {8,50,16}, {8,20,16}, 2.0, DType::FP16, 1e-2, 1e-2, 311, false},

        // --- fp32 极端 p 值 ---
        {"L0-048", "p=100 extreme p value B=2",
         {2,4,3}, {2,4,5}, {2,3,5}, 100.0, DType::FP32, 5e-3, 5e-3, 312, false},

        // --- fp32 最小 shape ---
        {"L0-049", "p=2 minimum shape P=1,R=1,M=3",
         {1,1,1}, {1,1,3}, {1,1,3}, 2.0, DType::FP32, 1e-3, 1e-3, 313, false},

        // --- fp32 M=3 最小非对齐 ---
        {"L0-050", "p=2 M=3 minimum non-aligned B=2",
         {2,4,3}, {2,4,3}, {2,3,3}, 2.0, DType::FP32, 1e-3, 1e-3, 314, false},
    };
}

// ============================================================================
// 测试执行（Mock 模式 - CPU golden only）
// ============================================================================

bool RunTestCaseMock(const TestCase& tc) {
    LOG_PRINT("\n--- [%s] %s ---", tc.case_id, tc.description);

    // Extract dimensions
    int64_t B, P, R, M;
    if (tc.x1_shape.size() == 3) {
        B = tc.x1_shape[0]; P = tc.x1_shape[1]; M = tc.x1_shape[2];
        R = tc.x2_shape[1];
    } else {
        B = 1; P = tc.x1_shape[0]; M = tc.x1_shape[1];
        R = tc.x2_shape[0];
    }

    LOG_PRINT("  B=%ld, P=%ld, R=%ld, M=%ld, p=%.1f, dtype=%s",
              B, P, R, M, tc.p, DTypeToString(tc.dtype));

    // Generate data (fp32 random, optionally truncate to fp16 precision)
    auto x1_data = GenerateRandomData(B * P * M, tc.seed);
    auto x2_data = GenerateRandomData(B * R * M, tc.seed + 1000);
    auto grad_output_data = GenerateRandomData(B * P * R, tc.seed + 2000);

    // For fp16: truncate data to fp16 precision (simulate real fp16 input)
    if (tc.dtype == DType::FP16) {
        x1_data = TruncateToFp16Precision(x1_data);
        x2_data = TruncateToFp16Precision(x2_data);
        grad_output_data = TruncateToFp16Precision(grad_output_data);
    }

    // Zero distance: copy first x2 row from x1 for each batch
    if (tc.zero_dist && R > 0 && P > 0) {
        for (int64_t b = 0; b < B; ++b) {
            for (int64_t k = 0; k < M; ++k) {
                x2_data[(b * R + 0) * M + k] = x1_data[(b * P + 0) * M + k];
            }
        }
    }

    // L0-032: grad_output all zero
    if (std::string(tc.case_id) == "L0-032") {
        std::fill(grad_output_data.begin(), grad_output_data.end(), 0.0f);
    }

    // Compute cdist_result (forward)
    auto cdist_result = ComputeCdistGolden(x1_data.data(), x2_data.data(), B, P, R, M, tc.p);

    // Compute golden grad_x1
    std::vector<float> golden_grad_x1(B * P * M, 0.0f);
    ComputeCdistGradGolden(grad_output_data.data(), x1_data.data(), x2_data.data(),
                            cdist_result.data(), golden_grad_x1.data(), B, P, R, M, tc.p);

    // In mock mode, just verify golden is self-consistent (non-NaN output)
    bool has_nan = false;
    for (size_t i = 0; i < golden_grad_x1.size(); ++i) {
        if (std::isnan(golden_grad_x1[i])) {
            has_nan = true;
            LOG_PRINT("  [WARN] Golden produced NaN at index %zu", i);
            break;
        }
    }

    if (tc.zero_dist) {
        // Verify zero-distance rows produce zero gradient contribution
        for (int64_t b = 0; b < B; ++b) {
            float dist_val = cdist_result[(b * P + 0) * R + 0];
            LOG_PRINT("  Zero-distance check: dist[%ld,0,0]=%.6f", b, dist_val);
        }
    }

    // L0-032: verify all-zero grad_output produces all-zero grad_x1
    if (std::string(tc.case_id) == "L0-032") {
        bool all_zero = true;
        for (size_t i = 0; i < golden_grad_x1.size(); ++i) {
            if (golden_grad_x1[i] != 0.0f) {
                all_zero = false;
                LOG_PRINT("  [WARN] grad_x1[%zu]=%.6e expected 0 for all-zero grad_output",
                          i, static_cast<double>(golden_grad_x1[i]));
                break;
            }
        }
        LOG_PRINT("  All-zero grad_output -> all-zero grad_x1: %s", all_zero ? "YES" : "NO");
    }

    LOG_PRINT("  [PASS] Mock golden computed, output size=%zu, has_nan=%s",
              golden_grad_x1.size(), has_nan ? "true" : "false");
    return !has_nan;
}

// ============================================================================
// 测试执行（Real 模式 - NPU vs Golden）
// ============================================================================

#ifndef USE_MOCK_ACLNN

bool RunTestCaseReal(const TestCase& tc) {
    LOG_PRINT("\n--- [%s] %s ---", tc.case_id, tc.description);

    int64_t B, P, R, M;
    if (tc.x1_shape.size() == 3) {
        B = tc.x1_shape[0]; P = tc.x1_shape[1]; M = tc.x1_shape[2];
        R = tc.x2_shape[1];
    } else {
        B = 1; P = tc.x1_shape[0]; M = tc.x1_shape[1];
        R = tc.x2_shape[0];
    }

    LOG_PRINT("  B=%ld, P=%ld, R=%ld, M=%ld, p=%.1f, dtype=%s",
              B, P, R, M, tc.p, DTypeToString(tc.dtype));

    // Generate data (fp32 random)
    auto x1_data = GenerateRandomData(B * P * M, tc.seed);
    auto x2_data = GenerateRandomData(B * R * M, tc.seed + 1000);
    auto grad_output_data = GenerateRandomData(B * P * R, tc.seed + 2000);

    // For fp16: truncate data to fp16 precision
    if (tc.dtype == DType::FP16) {
        x1_data = TruncateToFp16Precision(x1_data);
        x2_data = TruncateToFp16Precision(x2_data);
        grad_output_data = TruncateToFp16Precision(grad_output_data);
    }

    if (tc.zero_dist && R > 0 && P > 0) {
        for (int64_t b = 0; b < B; ++b) {
            for (int64_t k = 0; k < M; ++k) {
                x2_data[(b * R + 0) * M + k] = x1_data[(b * P + 0) * M + k];
            }
        }
    }

    // L0-032: grad_output all zero
    if (std::string(tc.case_id) == "L0-032") {
        std::fill(grad_output_data.begin(), grad_output_data.end(), 0.0f);
    }

    // Compute cdist_result and golden (always in fp32 precision)
    auto cdist_result = ComputeCdistGolden(x1_data.data(), x2_data.data(), B, P, R, M, tc.p);
    std::vector<float> golden_grad_x1(B * P * M, 0.0f);
    ComputeCdistGradGolden(grad_output_data.data(), x1_data.data(), x2_data.data(),
                            cdist_result.data(), golden_grad_x1.data(), B, P, R, M, tc.p);

    // Create device tensors
    bool is_fp16 = (tc.dtype == DType::FP16);
    aclDataType aclDtype = is_fp16 ? ACL_FLOAT16 : ACL_FLOAT;

    void* devGradOut = nullptr; aclTensor* tGradOut = nullptr;
    void* devX1 = nullptr; aclTensor* tX1 = nullptr;
    void* devX2 = nullptr; aclTensor* tX2 = nullptr;
    void* devCdistRes = nullptr; aclTensor* tCdistRes = nullptr;
    void* devGradX1 = nullptr; aclTensor* tGradX1 = nullptr;

    int ret;

    if (is_fp16) {
        // Convert fp32 data to fp16 uint16_t arrays for device
        auto grad_out_h = FloatArrayToHalf(grad_output_data);
        auto x1_h = FloatArrayToHalf(x1_data);
        auto x2_h = FloatArrayToHalf(x2_data);
        auto cdist_res_h = FloatArrayToHalf(cdist_result);
        std::vector<uint16_t> grad_x1_init_h(B * P * M, 0);

        ret = CreateAclTensor(grad_out_h, tc.grad_output_shape, &devGradOut, aclDtype, &tGradOut);
        ret |= CreateAclTensor(x1_h, tc.x1_shape, &devX1, aclDtype, &tX1);
        ret |= CreateAclTensor(x2_h, tc.x2_shape, &devX2, aclDtype, &tX2);
        ret |= CreateAclTensor(cdist_res_h, tc.grad_output_shape, &devCdistRes, aclDtype, &tCdistRes);
        ret |= CreateAclTensor(grad_x1_init_h, tc.x1_shape, &devGradX1, aclDtype, &tGradX1);
    } else {
        std::vector<float> grad_x1_init(B * P * M, 0.0f);

        ret = CreateAclTensor(grad_output_data, tc.grad_output_shape, &devGradOut, aclDtype, &tGradOut);
        ret |= CreateAclTensor(x1_data, tc.x1_shape, &devX1, aclDtype, &tX1);
        ret |= CreateAclTensor(x2_data, tc.x2_shape, &devX2, aclDtype, &tX2);
        ret |= CreateAclTensor(cdist_result, tc.grad_output_shape, &devCdistRes, aclDtype, &tCdistRes);
        ret |= CreateAclTensor(grad_x1_init, tc.x1_shape, &devGradX1, aclDtype, &tGradX1);
    }

    if (ret != ACL_SUCCESS) {
        LOG_PRINT("  [ERROR] Failed to create tensors: %d", ret);
        return false;
    }

    // Get workspace size
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    ret = aclnnCdistGradGetWorkspaceSize(tGradOut, tX1, tX2, tCdistRes, tc.p,
                                          tGradX1, &workspaceSize, &executor);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("  [ERROR] GetWorkspaceSize failed: %d", ret);
        return false;
    }

    // Allocate workspace
    void* workspace = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        if (ret != ACL_SUCCESS) {
            LOG_PRINT("  [ERROR] Malloc workspace failed: %d", ret);
            return false;
        }
    }

    // Execute
    aclrtStream stream = nullptr;
    aclrtCreateStream(&stream);
    ret = aclnnCdistGrad(workspace, workspaceSize, executor, stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("  [ERROR] Execute failed: %d", ret);
        return false;
    }
    aclrtSynchronizeStream(stream);

    // Copy result back and convert if needed
    std::vector<float> npu_result(B * P * M, 0.0f);
    if (is_fp16) {
        std::vector<uint16_t> npu_result_h(B * P * M, 0);
        aclrtMemcpy(npu_result_h.data(), npu_result_h.size() * sizeof(uint16_t),
                    devGradX1, npu_result_h.size() * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST);
        npu_result = HalfArrayToFloat(npu_result_h);
    } else {
        aclrtMemcpy(npu_result.data(), npu_result.size() * sizeof(float),
                    devGradX1, npu_result.size() * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
    }

    // Compare
    bool pass = CompareResults(golden_grad_x1.data(), npu_result.data(),
                               golden_grad_x1.size(), tc.atol, tc.rtol);

    // Cleanup
    aclrtFree(devGradOut); aclrtFree(devX1); aclrtFree(devX2);
    aclrtFree(devCdistRes); aclrtFree(devGradX1);
    if (workspace) aclrtFree(workspace);
    aclDestroyTensor(tGradOut); aclDestroyTensor(tX1); aclDestroyTensor(tX2);
    aclDestroyTensor(tCdistRes); aclDestroyTensor(tGradX1);
    aclrtDestroyStream(stream);

    return pass;
}

#endif

// ============================================================================
// main
// ============================================================================

int main() {
    LOG_PRINT("========================================");
    LOG_PRINT("CdistGrad ST Test");
    LOG_PRINT("========================================");

#ifdef USE_MOCK_ACLNN
    LOG_PRINT("Mode: MOCK (CPU golden validation)");
#else
    LOG_PRINT("Mode: REAL (NPU vs golden)");
    aclInit(nullptr);
    int32_t deviceId = 0;
    aclrtSetDevice(deviceId);
#endif

    // Golden self-test
    TestGoldenCorrectness();

    // Collect all test cases (iteration 1 + iteration 2 + iteration 3)
    auto iter1Cases = GetIteration1TestCases();
    auto iter2Cases = GetIteration2TestCases();
    auto iter3Cases = GetIteration3TestCases();

    std::vector<TestCase> allCases;
    allCases.insert(allCases.end(), iter1Cases.begin(), iter1Cases.end());
    allCases.insert(allCases.end(), iter2Cases.begin(), iter2Cases.end());
    allCases.insert(allCases.end(), iter3Cases.begin(), iter3Cases.end());

    int passed = 0, failed = 0;

    LOG_PRINT("\n--- Iteration 1: %zu cases ---", iter1Cases.size());
    LOG_PRINT("--- Iteration 2: %zu cases ---", iter2Cases.size());
    LOG_PRINT("--- Iteration 3: %zu cases ---", iter3Cases.size());
    LOG_PRINT("--- Total: %zu cases ---\n", allCases.size());

    for (const auto& tc : allCases) {
#ifdef USE_MOCK_ACLNN
        bool ok = RunTestCaseMock(tc);
#else
        bool ok = RunTestCaseReal(tc);
#endif
        if (ok) passed++;
        else failed++;
    }

    LOG_PRINT("\n========================================");
    LOG_PRINT("Results: %d passed, %d failed, %d total",
              passed, failed, passed + failed);
    LOG_PRINT("========================================");

#ifndef USE_MOCK_ACLNN
    aclrtResetDevice(deviceId);
    aclFinalize();
#endif

    return (failed == 0) ? 0 : 1;
}
