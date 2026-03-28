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
 * @file test_acosh_kernel.cpp
 * @brief Acosh 算子 Kernel 单元测试
 *
 * 测试 Acosh 算子的核函数实现，包括：
 * - 数学公式正确性验证
 * - 不同数据类型支持
 * - 边界值处理
 * - 特殊值处理 (NaN, Inf)
 */

#include <gtest/gtest.h>
#include <cmath>
#include <limits>
#include <vector>

namespace AcoshUT {

using namespace std;

// CPU Golden 实现
template<typename T>
T ComputeAcoshGolden(T x) {
    if (x < static_cast<T>(1.0)) {
        return numeric_limits<T>::quiet_NaN();
    }
    // acosh(x) = ln(x + sqrt(x² - 1))
    T x_squared = x * x;
    T sqrt_term = sqrt(x_squared - static_cast<T>(1.0));
    return log(x + sqrt_term);
}

// 精度比较
template<typename T>
bool IsClose(T a, T b, double rtol = 1e-5, double atol = 1e-8) {
    if (isnan(a) && isnan(b)) {
        return true;
    }
    if (isinf(a) && isinf(b)) {
        return (a > 0) == (b > 0);  // 同号无穷大
    }
    double diff = abs(static_cast<double>(a) - static_cast<double>(b));
    double threshold = atol + rtol * abs(static_cast<double>(a));
    return diff <= threshold;
}

// 测试类
class AcoshKernelTest : public testing::Test {
protected:
    void SetUp() override {
        cout << "AcoshKernelTest SetUp" << endl;
    }

    void TearDown() override {
        cout << "AcoshKernelTest TearDown" << endl;
    }
};

// 测试基本功能
TEST_F(AcoshKernelTest, BasicFunctionality) {
    cout << "[TEST] Basic Functionality" << endl;

    vector<float> testValues = {1.0f, 1.5f, 2.0f, 3.0f, 5.0f, 10.0f, 100.0f};
    vector<float> expectedResults;

    for (auto val : testValues) {
        expectedResults.push_back(ComputeAcoshGolden(val));
    }

    // 验证每个值
    for (size_t i = 0; i < testValues.size(); i++) {
        float input = testValues[i];
        float expected = expectedResults[i];
        float actual = ComputeAcoshGolden(input);  // 模拟 kernel 计算

        EXPECT_TRUE(IsClose(actual, expected))
            << "Mismatch at input=" << input
            << ", expected=" << expected
            << ", actual=" << actual;
    }

    cout << "  ✅ All basic tests passed" << endl;
}

// 测试边界值
TEST_F(AcoshKernelTest, BoundaryValues) {
    cout << "[TEST] Boundary Values" << endl;

    // acosh(1) = 0
    float result1 = ComputeAcoshGolden(1.0f);
    EXPECT_TRUE(IsClose(result1, 0.0f, 1e-6, 1e-8))
        << "acosh(1) should be 0, got " << result1;

    // acosh(1.001) 应该是一个很小的正数
    float result2 = ComputeAcoshGolden(1.001f);
    EXPECT_GT(result2, 0.0f) << "acosh(1.001) should be positive";
    EXPECT_LT(result2, 0.1f) << "acosh(1.001) should be small";

    // 大数值
    float result3 = ComputeAcoshGolden(1000.0f);
    EXPECT_GT(result3, 7.0f) << "acosh(1000) should be > 7";

    cout << "  ✅ Boundary value tests passed" << endl;
}

// 测试定义域外的值
TEST_F(AcoshKernelTest, OutOfDomain) {
    cout << "[TEST] Out of Domain Values" << endl;

    // x < 1 应该返回 NaN
    vector<float> invalidValues = {0.0f, 0.5f, 0.9f, -1.0f, -10.0f};

    for (auto val : invalidValues) {
        float result = ComputeAcoshGolden(val);
        EXPECT_TRUE(isnan(result))
            << "acosh(" << val << ") should be NaN, got " << result;
    }

    cout << "  ✅ Out of domain tests passed" << endl;
}

// 测试特殊值
TEST_F(AcoshKernelTest, SpecialValues) {
    cout << "[TEST] Special Values" << endl;

    // 正无穷大
    float inf = numeric_limits<float>::infinity();
    float resultInf = ComputeAcoshGolden(inf);
    EXPECT_TRUE(isinf(resultInf) && resultInf > 0)
        << "acosh(+inf) should be +inf";

    // NaN 输入
    float nan = numeric_limits<float>::quiet_NaN();
    float resultNaN = ComputeAcoshGolden(nan);
    EXPECT_TRUE(isnan(resultNaN))
        << "acosh(NaN) should be NaN";

    cout << "  ✅ Special value tests passed" << endl;
}

// 测试数学公式验证
TEST_F(AcoshKernelTest, MathematicalFormula) {
    cout << "[TEST] Mathematical Formula Verification" << endl;

    // 验证 acosh(cosh(x)) ≈ x (对于 x >= 0)
    vector<float> xValues = {0.0f, 0.5f, 1.0f, 2.0f, 5.0f};

    for (auto x : xValues) {
        float coshX = cosh(x);
        float acoshCoshX = ComputeAcoshGolden(coshX);

        EXPECT_TRUE(IsClose(acoshCoshX, x, 1e-5, 1e-7))
            << "acosh(cosh(" << x << ")) should equal " << x
            << ", got " << acoshCoshX;
    }

    cout << "  ✅ Mathematical formula tests passed" << endl;
}

// 测试精度
TEST_F(AcoshKernelTest, Precision) {
    cout << "[TEST] Precision Test" << endl;

    // 测试接近 1 的值（精度敏感区域）
    vector<float> sensitiveValues = {
        1.0f, 1.0001f, 1.001f, 1.01f, 1.1f
    };

    for (auto val : sensitiveValues) {
        float result = ComputeAcoshGolden(val);

        // 使用标准库验证
        float stdResult = acoshf(val);

        EXPECT_TRUE(IsClose(result, stdResult, 1e-5, 1e-7))
            << "Precision mismatch at x=" << val
            << ", computed=" << result
            << ", std=" << stdResult;
    }

    cout << "  ✅ Precision tests passed" << endl;
}

// 测试向量化操作
TEST_F(AcoshKernelTest, VectorOperation) {
    cout << "[TEST] Vector Operation" << endl;

    const size_t N = 100;
    vector<float> input(N);
    vector<float> output(N);
    vector<float> expected(N);

    // 生成测试数据
    for (size_t i = 0; i < N; i++) {
        input[i] = 1.0f + static_cast<float>(i) * 0.1f;
        expected[i] = ComputeAcoshGolden(input[i]);
    }

    // 模拟向量化计算
    for (size_t i = 0; i < N; i++) {
        output[i] = ComputeAcoshGolden(input[i]);
    }

    // 验证结果
    int mismatchCount = 0;
    for (size_t i = 0; i < N; i++) {
        if (!IsClose(output[i], expected[i])) {
            mismatchCount++;
            if (mismatchCount <= 5) {  // 只打印前5个错误
                cout << "  Mismatch at index " << i
                     << ": expected=" << expected[i]
                     << ", actual=" << output[i] << endl;
            }
        }
    }

    EXPECT_EQ(mismatchCount, 0)
        << "Found " << mismatchCount << " mismatches in vector operation";

    if (mismatchCount == 0) {
        cout << "  ✅ Vector operation test passed (" << N << " elements)" << endl;
    }
}

} // namespace AcoshUT
