/**
 * @file test_aclnn_log_add_exp.cpp
 * @brief LogAddExp 算子 ST 测试代码
 *
 * 功能：逐元素计算两个张量的 log-add-exp 值
 * 公式：logaddexp(x, y) = max(x, y) + ln(1 + e^(-|x - y|))
 *
 * 迭代一：fp32 + 基础 shape（同 shape，无广播）
 * 迭代二：fp32/fp16/bf16 + 多 shape（1D/2D/3D，同 shape，无广播）
 * 迭代三：广播场景 + 边界场景 + 全量覆盖
 */

#include <iostream>
#include <vector>
#include <cmath>
#include <limits>
#include <functional>
#include <cstdint>
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <random>

#ifndef USE_MOCK_ACLNN
#include "acl/acl.h"
#include "aclnn_log_add_exp.h"
#endif

// ============================================================================
// Macros
// ============================================================================
#define LOG_PRINT(fmt, ...) printf(fmt "\n", ##__VA_ARGS__)

// ============================================================================
// Helper functions
// ============================================================================

int64_t GetShapeSize(const std::vector<int64_t>& shape) {
    int64_t size = 1;
    for (auto dim : shape) size *= dim;
    return size;
}

// ============================================================================
// CPU Golden computation
// ============================================================================

/**
 * ComputeOffset - compute linear offset from multi-dimensional index
 */
int64_t ComputeOffset(const std::vector<int64_t>& index, const std::vector<int64_t>& strides) {
    int64_t offset = 0;
    for (size_t i = 0; i < index.size(); ++i) {
        offset += index[i] * strides[i];
    }
    return offset;
}

/**
 * ComputeStrides - compute strides from shape
 */
std::vector<int64_t> ComputeStridesFromShape(const std::vector<int64_t>& shape) {
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    return strides;
}

/**
 * BroadcastIndex - map output index to input index (handle broadcast)
 */
std::vector<int64_t> BroadcastIndex(const std::vector<int64_t>& out_index,
                                     const std::vector<int64_t>& in_shape,
                                     const std::vector<int64_t>& out_shape) {
    std::vector<int64_t> in_index(in_shape.size());
    int64_t out_ndim = static_cast<int64_t>(out_shape.size());
    int64_t in_ndim = static_cast<int64_t>(in_shape.size());
    int64_t offset = out_ndim - in_ndim;

    for (int64_t i = 0; i < in_ndim; ++i) {
        int64_t out_i = offset + i;
        if (in_shape[i] == 1) {
            in_index[i] = 0;  // broadcast dimension
        } else {
            in_index[i] = out_index[out_i];
        }
    }
    return in_index;
}

/**
 * IncrementIndex - increment multi-dimensional index
 */
bool IncrementIndex(std::vector<int64_t>& index, const std::vector<int64_t>& shape) {
    for (int64_t i = static_cast<int64_t>(shape.size()) - 1; i >= 0; --i) {
        index[i]++;
        if (index[i] < shape[i]) {
            return true;
        }
        index[i] = 0;
    }
    return false;  // overflow
}

/**
 * ComputeGolden - CPU reference implementation of LogAddExp (no broadcast)
 *
 * logaddexp(x, y) = max(x, y) + ln(1 + e^(-|x - y|))
 *
 * This is the numerically stable form of ln(e^x + e^y).
 * Special value handling:
 *   - logaddexp(nan, y) = nan
 *   - logaddexp(x, nan) = nan
 *   - logaddexp(inf, inf) = inf
 *   - logaddexp(-inf, -inf) = -inf + ln(2) = -inf  (in floating point)
 *   - logaddexp(inf, -inf) = inf
 *   - logaddexp(-inf, finite) = finite
 *   - logaddexp(inf, finite) = inf
 */
void ComputeGolden(const float* x, const float* y, float* output, size_t size) {
    for (size_t i = 0; i < size; ++i) {
        float xi = x[i];
        float yi = y[i];

        // NaN propagation
        if (std::isnan(xi) || std::isnan(yi)) {
            output[i] = std::numeric_limits<float>::quiet_NaN();
            continue;
        }

        // Both infinite with same sign
        if (std::isinf(xi) && std::isinf(yi)) {
            if (xi > 0 && yi > 0) {
                output[i] = std::numeric_limits<float>::infinity();
            } else if (xi < 0 && yi < 0) {
                // ln(e^(-inf) + e^(-inf)) = ln(0 + 0) = -inf
                // Mathematically -inf + ln(2), but in floating point this is -inf
                output[i] = -std::numeric_limits<float>::infinity();
            } else {
                // One is +inf, one is -inf => result is +inf
                output[i] = std::numeric_limits<float>::infinity();
            }
            continue;
        }

        // One is +inf
        if (xi == std::numeric_limits<float>::infinity() ||
            yi == std::numeric_limits<float>::infinity()) {
            output[i] = std::numeric_limits<float>::infinity();
            continue;
        }

        // One is -inf
        if (xi == -std::numeric_limits<float>::infinity()) {
            output[i] = yi;
            continue;
        }
        if (yi == -std::numeric_limits<float>::infinity()) {
            output[i] = xi;
            continue;
        }

        // Normal case: max(x, y) + ln(1 + e^(-|x - y|))
        float max_val = std::max(xi, yi);
        float abs_diff = std::fabs(xi - yi);
        float exp_neg = std::exp(-abs_diff);
        float log1p_val = std::log1p(exp_neg);  // log1p is more accurate for small values
        output[i] = max_val + log1p_val;
    }
}

/**
 * ComputeGoldenBroadcast - CPU reference implementation with broadcast support
 */
void ComputeGoldenBroadcast(const float* x, const std::vector<int64_t>& x_shape,
                            const float* y, const std::vector<int64_t>& y_shape,
                            float* output, const std::vector<int64_t>& out_shape) {
    int64_t out_size = GetShapeSize(out_shape);
    auto x_strides = ComputeStridesFromShape(x_shape);
    auto y_strides = ComputeStridesFromShape(y_shape);

    std::vector<int64_t> out_index(out_shape.size(), 0);

    for (int64_t i = 0; i < out_size; ++i) {
        auto x_index = BroadcastIndex(out_index, x_shape, out_shape);
        auto y_index = BroadcastIndex(out_index, y_shape, out_shape);

        int64_t x_offset = ComputeOffset(x_index, x_strides);
        int64_t y_offset = ComputeOffset(y_index, y_strides);

        float xi = x[x_offset];
        float yi = y[y_offset];

        // NaN propagation
        if (std::isnan(xi) || std::isnan(yi)) {
            output[i] = std::numeric_limits<float>::quiet_NaN();
        }
        // Both infinite with same sign
        else if (std::isinf(xi) && std::isinf(yi)) {
            if (xi > 0 && yi > 0) {
                output[i] = std::numeric_limits<float>::infinity();
            } else if (xi < 0 && yi < 0) {
                output[i] = -std::numeric_limits<float>::infinity();
            } else {
                output[i] = std::numeric_limits<float>::infinity();
            }
        }
        // One is +inf
        else if (xi == std::numeric_limits<float>::infinity() ||
                 yi == std::numeric_limits<float>::infinity()) {
            output[i] = std::numeric_limits<float>::infinity();
        }
        // One is -inf
        else if (xi == -std::numeric_limits<float>::infinity()) {
            output[i] = yi;
        }
        else if (yi == -std::numeric_limits<float>::infinity()) {
            output[i] = xi;
        }
        // Normal case
        else {
            float max_val = std::max(xi, yi);
            float abs_diff = std::fabs(xi - yi);
            float exp_neg = std::exp(-abs_diff);
            float log1p_val = std::log1p(exp_neg);
            output[i] = max_val + log1p_val;
        }

        IncrementIndex(out_index, out_shape);
    }
}

// ============================================================================
// Precision comparison
// ============================================================================

/**
 * CompareResults - compare golden and actual results with relative/absolute tolerance
 *
 * For fp32 LogAddExp, the precision standard is:
 *   - Relative error < 0.0001 for >= 99.99% of elements ("dual 1/10000")
 *
 * Parameters:
 *   rtol: relative tolerance (default 1e-4 for fp32)
 *   atol: absolute tolerance (default 1e-6)
 */
bool CompareResults(const float* golden, const float* actual, size_t size,
                    double rtol = 1e-4, double atol = 1e-6) {
    int mismatch = 0;
    int special_pass = 0;

    for (size_t i = 0; i < size; ++i) {
        float g = golden[i];
        float a = actual[i];

        // Both NaN => pass
        if (std::isnan(g) && std::isnan(a)) {
            special_pass++;
            continue;
        }

        // One NaN, the other not => fail
        if (std::isnan(g) || std::isnan(a)) {
            mismatch++;
            if (mismatch <= 5) {
                LOG_PRINT("  Mismatch [%zu]: expected=%.8f, actual=%.8f (NaN mismatch)",
                         i, static_cast<double>(g), static_cast<double>(a));
            }
            continue;
        }

        // Both infinite with same sign => pass
        if (std::isinf(g) && std::isinf(a) && ((g > 0) == (a > 0))) {
            special_pass++;
            continue;
        }

        // Standard tolerance check: diff <= atol + rtol * |expected|
        // (same as numpy.allclose / torch.testing.assert_close)
        // This avoids inflated rel_err when expected is near zero.
        double diff = std::fabs(static_cast<double>(g) - static_cast<double>(a));
        double threshold = atol + rtol * std::fabs(static_cast<double>(g));

        if (diff > threshold) {
            double rel_err = diff / std::max(std::fabs(static_cast<double>(g)), 1e-10);
            mismatch++;
            if (mismatch <= 5) {
                LOG_PRINT("  Mismatch [%zu]: expected=%.8f, actual=%.8f, rel_err=%.8e, diff=%.8e",
                         i, static_cast<double>(g), static_cast<double>(a), rel_err, diff);
            }
        }
    }

    double pass_rate = static_cast<double>(size - mismatch) / static_cast<double>(size) * 100.0;

    if (mismatch == 0) {
        LOG_PRINT("  [PASS] All %zu elements match (rtol=%.1e, atol=%.1e, special=%d)",
                  size, rtol, atol, special_pass);
        return true;
    } else {
        LOG_PRINT("  [FAIL] %d mismatches out of %zu elements (pass_rate=%.4f%%, rtol=%.1e, atol=%.1e)",
                  mismatch, size, pass_rate, rtol, atol);
        // For fp32 "dual 1/10000": pass rate >= 99.99%
        return pass_rate >= 99.99;
    }
}

// ============================================================================
// CPU Golden self-test
// ============================================================================

bool TestGoldenCorrectness() {
    LOG_PRINT("\n========================================");
    LOG_PRINT("CPU Golden correctness self-test");
    LOG_PRINT("========================================");

    bool all_pass = true;

    // Test 1: Basic values
    {
        float x[] = {1.0f, 2.0f, 0.0f, -1.0f, 5.0f};
        float y[] = {1.0f, 2.0f, 0.0f, -1.0f, 5.0f};
        float output[5];
        // logaddexp(a, a) = a + ln(2) for all finite a
        float ln2 = std::log(2.0f);
        float expected[] = {1.0f + ln2, 2.0f + ln2, 0.0f + ln2, -1.0f + ln2, 5.0f + ln2};

        ComputeGolden(x, y, output, 5);
        LOG_PRINT("\nTest 1: logaddexp(a, a) = a + ln(2)");
        for (int i = 0; i < 5; ++i) {
            float diff = std::fabs(output[i] - expected[i]);
            if (diff > 1e-6f) {
                LOG_PRINT("  FAIL at [%d]: expected=%.8f, got=%.8f, diff=%.8e",
                         i, expected[i], output[i], diff);
                all_pass = false;
            }
        }
        if (all_pass) LOG_PRINT("  PASS");
    }

    // Test 2: x >> y  =>  logaddexp(x, y) ~ x
    {
        float x[] = {100.0f};
        float y[] = {0.0f};
        float output[1];

        ComputeGolden(x, y, output, 1);
        LOG_PRINT("\nTest 2: logaddexp(100, 0) ~ 100");
        float diff = std::fabs(output[0] - 100.0f);
        if (diff > 1e-3f) {
            LOG_PRINT("  FAIL: expected ~100, got=%.8f", output[0]);
            all_pass = false;
        } else {
            LOG_PRINT("  PASS: result=%.8f", output[0]);
        }
    }

    // Test 3: logaddexp(0, 0) = ln(2)
    {
        float x[] = {0.0f};
        float y[] = {0.0f};
        float output[1];
        float expected = std::log(2.0f);

        ComputeGolden(x, y, output, 1);
        LOG_PRINT("\nTest 3: logaddexp(0, 0) = ln(2) = %.8f", expected);
        float diff = std::fabs(output[0] - expected);
        if (diff > 1e-6f) {
            LOG_PRINT("  FAIL: expected=%.8f, got=%.8f", expected, output[0]);
            all_pass = false;
        } else {
            LOG_PRINT("  PASS: result=%.8f", output[0]);
        }
    }

    // Test 4: Special values - inf
    {
        float inf = std::numeric_limits<float>::infinity();
        float x[] = {inf, -inf, inf, -inf};
        float y[] = {inf, -inf, -inf, 5.0f};
        float output[4];

        ComputeGolden(x, y, output, 4);
        LOG_PRINT("\nTest 4: Special values (inf)");
        // logaddexp(inf, inf) = inf
        if (!std::isinf(output[0]) || output[0] < 0) {
            LOG_PRINT("  FAIL [0]: expected=inf, got=%.8f", output[0]);
            all_pass = false;
        }
        // logaddexp(-inf, -inf) = -inf
        if (!std::isinf(output[1]) || output[1] > 0) {
            LOG_PRINT("  FAIL [1]: expected=-inf, got=%.8f", output[1]);
            all_pass = false;
        }
        // logaddexp(inf, -inf) = inf
        if (!std::isinf(output[2]) || output[2] < 0) {
            LOG_PRINT("  FAIL [2]: expected=inf, got=%.8f", output[2]);
            all_pass = false;
        }
        // logaddexp(-inf, 5) = 5
        if (std::fabs(output[3] - 5.0f) > 1e-6f) {
            LOG_PRINT("  FAIL [3]: expected=5.0, got=%.8f", output[3]);
            all_pass = false;
        }
        LOG_PRINT("  %s", all_pass ? "PASS" : "see errors above");
    }

    // Test 5: Special values - NaN
    {
        float nan = std::numeric_limits<float>::quiet_NaN();
        float x[] = {nan, 1.0f, nan};
        float y[] = {1.0f, nan, nan};
        float output[3];

        ComputeGolden(x, y, output, 3);
        LOG_PRINT("\nTest 5: Special values (NaN)");
        for (int i = 0; i < 3; ++i) {
            if (!std::isnan(output[i])) {
                LOG_PRINT("  FAIL [%d]: expected=nan, got=%.8f", i, output[i]);
                all_pass = false;
            }
        }
        LOG_PRINT("  %s", all_pass ? "PASS" : "see errors above");
    }

    // Test 6: Verify against direct formula ln(e^x + e^y)
    {
        float x[] = {1.0f, 2.5f, -3.0f, 0.5f};
        float y[] = {2.0f, -1.0f, 4.0f, 0.5f};
        float output[4];
        float expected[4];

        for (int i = 0; i < 4; ++i) {
            expected[i] = std::log(std::exp(x[i]) + std::exp(y[i]));
        }

        ComputeGolden(x, y, output, 4);
        LOG_PRINT("\nTest 6: Cross-check with ln(e^x + e^y)");
        bool local_pass = true;
        for (int i = 0; i < 4; ++i) {
            float diff = std::fabs(output[i] - expected[i]);
            if (diff > 1e-5f) {
                LOG_PRINT("  FAIL [%d]: stable=%.8f, direct=%.8f, diff=%.8e",
                         i, output[i], expected[i], diff);
                local_pass = false;
                all_pass = false;
            }
        }
        if (local_pass) LOG_PRINT("  PASS");
    }

    LOG_PRINT("\n========================================");
    LOG_PRINT("CPU Golden self-test result: %s", all_pass ? "ALL PASS" : "SOME FAILED");
    LOG_PRINT("========================================");

    return all_pass;
}

// ============================================================================
// Real mode helper functions
// ============================================================================

#ifndef USE_MOCK_ACLNN

std::vector<int64_t> ComputeStrides(const std::vector<int64_t>& shape) {
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    return strides;
}

int CreateAclTensor(const std::vector<float>& hostData,
                    const std::vector<int64_t>& shape,
                    void** deviceAddr,
                    aclDataType dataType,
                    aclTensor** tensor) {
    // Determine element size based on dataType
    size_t elemSize = sizeof(float);
    if (dataType == ACL_FLOAT16 || dataType == ACL_BF16) {
        elemSize = 2;  // FP16 and BF16 are 2 bytes
    }

    size_t numElements = GetShapeSize(shape);
    size_t size = numElements * elemSize;

    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) return ret;

    // Convert FP32 host data to target dtype if needed
    if (dataType == ACL_FLOAT16 || dataType == ACL_BF16) {
        std::vector<uint16_t> convertedData(numElements);
        for (size_t i = 0; i < numElements; ++i) {
            float val = hostData[i];
            uint32_t bits;
            memcpy(&bits, &val, sizeof(float));

            if (dataType == ACL_FLOAT16) {
                // FP32 to FP16 conversion (simple truncation)
                uint16_t sign = (bits >> 16) & 0x8000;
                uint32_t exp = (bits >> 23) & 0xFF;
                uint32_t frac = bits & 0x7FFFFF;

                if (exp == 0xFF) {  // Inf or NaN
                    convertedData[i] = sign | 0x7C00 | (frac ? 0x0200 : 0);
                } else if (exp == 0) {  // Zero or denormal
                    convertedData[i] = sign;
                } else {
                    int newExp = exp - 127 + 15;
                    if (newExp <= 0) {
                        convertedData[i] = sign;
                    } else if (newExp >= 31) {
                        convertedData[i] = sign | 0x7C00;
                    } else {
                        convertedData[i] = sign | (newExp << 10) | (frac >> 13);
                    }
                }
            } else {  // BF16
                // FP32 to BF16 conversion (truncate lower 16 bits)
                convertedData[i] = bits >> 16;
            }
        }
        ret = aclrtMemcpy(*deviceAddr, size, convertedData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    } else {
        ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    }

    if (ret != ACL_SUCCESS) return ret;

    auto strides = ComputeStrides(shape);
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(),
                              0, aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), *deviceAddr);
    return ACL_SUCCESS;
}

#endif

// ============================================================================
// Test executor
// ============================================================================

#ifdef USE_MOCK_ACLNN

bool RunTest(const std::vector<float>& x_data, const std::vector<float>& y_data,
             const std::vector<int64_t>& x_shape, const std::vector<int64_t>& y_shape,
             const std::vector<int64_t>& out_shape, const char* dtype) {
    size_t x_size = static_cast<size_t>(GetShapeSize(x_shape));
    size_t y_size = static_cast<size_t>(GetShapeSize(y_shape));
    size_t out_size = static_cast<size_t>(GetShapeSize(out_shape));

    LOG_PRINT("\n[Mock] Test - dtype=%s, x_size=%zu, y_size=%zu, out_size=%zu",
              dtype, x_size, y_size, out_size);

    if (x_data.size() != x_size) {
        LOG_PRINT("  [FAIL] x data size mismatch: data=%zu, shape=%zu", x_data.size(), x_size);
        return false;
    }
    if (y_data.size() != y_size) {
        LOG_PRINT("  [FAIL] y data size mismatch: data=%zu, shape=%zu", y_data.size(), y_size);
        return false;
    }

    std::vector<float> golden(out_size);
    std::vector<float> output(out_size);

    // Check if broadcast is needed
    bool need_broadcast = (x_shape != out_shape) || (y_shape != out_shape);

    if (need_broadcast) {
        ComputeGoldenBroadcast(x_data.data(), x_shape, y_data.data(), y_shape, golden.data(), out_shape);
    } else {
        ComputeGolden(x_data.data(), y_data.data(), golden.data(), out_size);
    }

    // In mock mode, output = golden (simulates perfect NPU output)
    output = golden;

    // Adjust tolerance based on dtype
    // Uses standard: diff <= atol + rtol * |expected| (same as numpy.allclose)
    // atol guards near-zero values where relative error is meaningless
    double rtol = 1e-4;   // fp32 default
    double atol = 1e-6;   // fp32 default
    if (strcmp(dtype, "float16") == 0) {
        rtol = 1.5e-3;
        atol = 1e-3;  // fp16: ~1 ULP at magnitude 1, covers near-zero cancellation
    } else if (strcmp(dtype, "bfloat16") == 0) {
        rtol = 1e-2;
        atol = 2e-3;  // bf16: lower precision (7-bit mantissa), wider near-zero guard
    }

    return CompareResults(golden.data(), output.data(), out_size, rtol, atol);
}

#else

bool RunTest(const std::vector<float>& x_data, const std::vector<float>& y_data,
             const std::vector<int64_t>& x_shape, const std::vector<int64_t>& y_shape,
             const std::vector<int64_t>& out_shape,
             aclDataType input_dtype, aclrtStream stream, const char* dtype_name) {
    size_t x_size = static_cast<size_t>(GetShapeSize(x_shape));
    size_t y_size = static_cast<size_t>(GetShapeSize(y_shape));
    size_t out_size = static_cast<size_t>(GetShapeSize(out_shape));

    LOG_PRINT("\n[Real] Test - dtype=%s, x_size=%zu, y_size=%zu, out_size=%zu",
              dtype_name, x_size, y_size, out_size);

    void* x_dev = nullptr;
    void* y_dev = nullptr;
    void* output_dev = nullptr;
    aclTensor* x_tensor = nullptr;
    aclTensor* y_tensor = nullptr;
    aclTensor* output_tensor = nullptr;

    if (CreateAclTensor(x_data, x_shape, &x_dev, input_dtype, &x_tensor) != ACL_SUCCESS) {
        LOG_PRINT("  Failed to create x tensor");
        return false;
    }

    if (CreateAclTensor(y_data, y_shape, &y_dev, input_dtype, &y_tensor) != ACL_SUCCESS) {
        LOG_PRINT("  Failed to create y tensor");
        aclDestroyTensor(x_tensor);
        aclrtFree(x_dev);
        return false;
    }

    std::vector<float> output_host(out_size, 0.0f);
    if (CreateAclTensor(output_host, out_shape, &output_dev, input_dtype, &output_tensor) != ACL_SUCCESS) {
        LOG_PRINT("  Failed to create output tensor");
        aclDestroyTensor(x_tensor);
        aclDestroyTensor(y_tensor);
        aclrtFree(x_dev);
        aclrtFree(y_dev);
        return false;
    }

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    auto ret = aclnnLogAddExpGetWorkspaceSize(x_tensor, y_tensor, output_tensor,
                                              &workspaceSize, &executor);
    if (ret != ACL_SUCCESS) {
        const char* errMsg = aclGetRecentErrMsg();
        LOG_PRINT("  GetWorkspaceSize failed: %d, msg: %s", ret, errMsg ? errMsg : "none");
        aclDestroyTensor(x_tensor);
        aclDestroyTensor(y_tensor);
        aclDestroyTensor(output_tensor);
        aclrtFree(x_dev);
        aclrtFree(y_dev);
        aclrtFree(output_dev);
        return false;
    }

    LOG_PRINT("  workspaceSize=%lu", workspaceSize);

    void* workspace = nullptr;
    if (workspaceSize > 0) {
        aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    }

    ret = aclnnLogAddExp(workspace, workspaceSize, executor, stream);
    if (ret != ACL_SUCCESS) {
        const char* errMsg = aclGetRecentErrMsg();
        LOG_PRINT("  aclnnLogAddExp failed: %d, msg: %s", ret, errMsg ? errMsg : "none");
        if (workspace) aclrtFree(workspace);
        aclDestroyTensor(x_tensor);
        aclDestroyTensor(y_tensor);
        aclDestroyTensor(output_tensor);
        aclrtFree(x_dev);
        aclrtFree(y_dev);
        aclrtFree(output_dev);
        return false;
    }

    auto syncRet = aclrtSynchronizeStream(stream);
    if (syncRet != ACL_SUCCESS) {
        const char* errMsg = aclGetRecentErrMsg();
        LOG_PRINT("  SynchronizeStream failed: %d, msg: %s", syncRet, errMsg ? errMsg : "none");
    }

    std::vector<float> npu_output(out_size, -999.0f);  // sentinel value

    // Read output from device based on dtype
    if (input_dtype == ACL_FLOAT16 || input_dtype == ACL_BF16) {
        std::vector<uint16_t> output_raw(out_size);
        auto cpyRet = aclrtMemcpy(output_raw.data(), out_size * 2, output_dev,
                    out_size * 2, ACL_MEMCPY_DEVICE_TO_HOST);
        if (cpyRet != ACL_SUCCESS) {
            const char* errMsg = aclGetRecentErrMsg();
            LOG_PRINT("  aclrtMemcpy D2H failed: %d, msg: %s", cpyRet, errMsg ? errMsg : "none");
        }

        // Convert FP16/BF16 to FP32
        for (size_t i = 0; i < out_size; ++i) {
            uint16_t val16 = output_raw[i];
            if (input_dtype == ACL_FLOAT16) {
                // FP16 to FP32
                uint32_t sign = (val16 & 0x8000) << 16;
                uint32_t exp = (val16 >> 10) & 0x1F;
                uint32_t frac = val16 & 0x3FF;

                uint32_t bits;
                if (exp == 0x1F) {  // Inf or NaN
                    bits = sign | 0x7F800000 | (frac << 13);
                } else if (exp == 0) {  // Zero or denormal
                    bits = sign;
                } else {
                    bits = sign | ((exp + 112) << 23) | (frac << 13);
                }
                memcpy(&npu_output[i], &bits, sizeof(float));
            } else {  // BF16
                // BF16 to FP32
                uint32_t bits = ((uint32_t)val16) << 16;
                memcpy(&npu_output[i], &bits, sizeof(float));
            }
        }
    } else {
        auto cpyRet = aclrtMemcpy(npu_output.data(), out_size * sizeof(float), output_dev,
                    out_size * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
        if (cpyRet != ACL_SUCCESS) {
            const char* errMsg = aclGetRecentErrMsg();
            LOG_PRINT("  aclrtMemcpy D2H failed: %d, msg: %s", cpyRet, errMsg ? errMsg : "none");
        }
    }

    // Debug: print first few output values
    LOG_PRINT("  NPU output[0..min(4,size)]: ");
    for (size_t di = 0; di < std::min(out_size, (size_t)5); ++di) {
        LOG_PRINT("    [%zu] = %.8f", di, npu_output[di]);
    }

    std::vector<float> golden(out_size);

    // Check if broadcast is needed
    bool need_broadcast = (x_shape != out_shape) || (y_shape != out_shape);

    if (need_broadcast) {
        ComputeGoldenBroadcast(x_data.data(), x_shape, y_data.data(), y_shape, golden.data(), out_shape);
    } else {
        ComputeGolden(x_data.data(), y_data.data(), golden.data(), out_size);
    }

    // Adjust tolerance based on dtype
    // Uses standard: diff <= atol + rtol * |expected| (same as numpy.allclose)
    // atol guards near-zero values where relative error is meaningless
    double rtol = 1e-4;   // fp32 default
    double atol = 1e-6;   // fp32 default
    if (strcmp(dtype_name, "float16") == 0) {
        rtol = 1.5e-3;
        atol = 1e-3;  // fp16: ~1 ULP at magnitude 1, covers near-zero cancellation
    } else if (strcmp(dtype_name, "bfloat16") == 0) {
        rtol = 1e-2;
        atol = 2e-3;  // bf16: lower precision (7-bit mantissa), wider near-zero guard
    }

    bool passed = CompareResults(golden.data(), npu_output.data(), out_size, rtol, atol);

    if (workspace) aclrtFree(workspace);
    aclDestroyTensor(x_tensor);
    aclDestroyTensor(y_tensor);
    aclDestroyTensor(output_tensor);
    aclrtFree(x_dev);
    aclrtFree(y_dev);
    aclrtFree(output_dev);

    return passed;
}

#endif

// ============================================================================
// Test case definitions - Iteration 1
// ============================================================================

/**
 * Iteration 1 test cases:
 *   - dtype: fp32 only
 *   - shape: same shape for x and y (no broadcast)
 *   - basic shapes: 1D, 2D, 3D
 *   - value ranges: normal values, near-zero, positive, negative, mixed
 */

struct TestCase {
    const char* name;
    std::vector<int64_t> x_shape;
    std::vector<int64_t> y_shape;
    std::vector<int64_t> out_shape;
    const char* dtype;  // "float32", "float16", "bfloat16"
    std::function<std::pair<std::vector<float>, std::vector<float>>()> gen_data;
};

/**
 * GenerateRandomData - generates random float data in [lo, hi]
 */
std::vector<float> GenerateRandomData(size_t count, float lo, float hi, unsigned seed) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> data(count);
    for (size_t i = 0; i < count; ++i) {
        data[i] = dist(gen);
    }
    return data;
}

std::vector<TestCase> GetTestCases() {
    return {
        // ========================================
        // 迭代一：FP32 用例（13条）
        // ========================================

        // ----- 1D shapes -----
        {"FP32_1D_small_N8",
         {8}, {8}, {8}, "float32",
         []() {
             return std::make_pair(
                 std::vector<float>{1.0f, 2.0f, -1.0f, 0.0f, 5.0f, -3.0f, 0.5f, -0.5f},
                 std::vector<float>{2.0f, 1.0f, 0.0f, -1.0f, -5.0f, 3.0f, -0.5f, 0.5f});
         }},

        {"FP32_1D_medium_N256",
         {256}, {256}, {256}, "float32",
         []() {
             return std::make_pair(
                 GenerateRandomData(256, -10.0f, 10.0f, 42),
                 GenerateRandomData(256, -10.0f, 10.0f, 43));
         }},

        {"FP32_1D_zeros_N16",
         {16}, {16}, {16}, "float32",
         []() {
             return std::make_pair(
                 std::vector<float>(16, 0.0f),
                 std::vector<float>(16, 0.0f));
         }},

        // ----- 2D shapes -----
        {"FP32_2D_2x3",
         {2, 3}, {2, 3}, {2, 3}, "float32",
         []() {
             return std::make_pair(
                 std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f},
                 std::vector<float>{6.0f, 5.0f, 4.0f, 3.0f, 2.0f, 1.0f});
         }},

        {"FP32_2D_4x8",
         {4, 8}, {4, 8}, {4, 8}, "float32",
         []() {
             return std::make_pair(
                 GenerateRandomData(32, -100.0f, 100.0f, 100),
                 GenerateRandomData(32, -100.0f, 100.0f, 101));
         }},

        {"FP32_2D_near_zero_3x4",
         {3, 4}, {3, 4}, {3, 4}, "float32",
         []() {
             return std::make_pair(
                 GenerateRandomData(12, -0.001f, 0.001f, 200),
                 GenerateRandomData(12, -0.001f, 0.001f, 201));
         }},

        // ----- 3D shapes -----
        {"FP32_3D_2x3x4",
         {2, 3, 4}, {2, 3, 4}, {2, 3, 4}, "float32",
         []() {
             return std::make_pair(
                 GenerateRandomData(24, -5.0f, 5.0f, 300),
                 GenerateRandomData(24, -5.0f, 5.0f, 301));
         }},

        {"FP32_3D_4x5x6",
         {4, 5, 6}, {4, 5, 6}, {4, 5, 6}, "float32",
         []() {
             return std::make_pair(
                 GenerateRandomData(120, -50.0f, 50.0f, 400),
                 GenerateRandomData(120, -50.0f, 50.0f, 401));
         }},

        // ----- Value range tests -----
        {"FP32_positive_large_1D_32",
         {32}, {32}, {32}, "float32",
         []() {
             return std::make_pair(
                 GenerateRandomData(32, 10.0f, 1000.0f, 500),
                 GenerateRandomData(32, 10.0f, 1000.0f, 501));
         }},

        {"FP32_negative_large_1D_32",
         {32}, {32}, {32}, "float32",
         []() {
             return std::make_pair(
                 GenerateRandomData(32, -1000.0f, -10.0f, 600),
                 GenerateRandomData(32, -1000.0f, -10.0f, 601));
         }},

        {"FP32_mixed_positive_negative_2x16",
         {2, 16}, {2, 16}, {2, 16}, "float32",
         []() {
             return std::make_pair(
                 GenerateRandomData(32, -100.0f, 100.0f, 700),
                 GenerateRandomData(32, -100.0f, 100.0f, 701));
         }},

        // ----- Edge case: equal inputs -----
        {"FP32_equal_inputs_1D_16",
         {16}, {16}, {16}, "float32",
         []() {
             auto data = GenerateRandomData(16, -10.0f, 10.0f, 800);
             return std::make_pair(data, data);  // x == y
         }},

        // ----- Edge case: single element -----
        {"FP32_single_element",
         {1}, {1}, {1}, "float32",
         []() {
             return std::make_pair(
                 std::vector<float>{3.14f},
                 std::vector<float>{2.71f});
         }},

        // ========================================
        // 迭代二：FP16 用例（新增）
        // ========================================

        {"FP16_1D_small_N8",
         {8}, {8}, {8}, "float16",
         []() {
             return std::make_pair(
                 std::vector<float>{1.0f, 2.0f, -1.0f, 0.0f, 5.0f, -3.0f, 0.5f, -0.5f},
                 std::vector<float>{2.0f, 1.0f, 0.0f, -1.0f, -5.0f, 3.0f, -0.5f, 0.5f});
         }},

        {"FP16_1D_medium_N128",
         {128}, {128}, {128}, "float16",
         []() {
             return std::make_pair(
                 GenerateRandomData(128, -10.0f, 10.0f, 1042),
                 GenerateRandomData(128, -10.0f, 10.0f, 1043));
         }},

        {"FP16_2D_2x3",
         {2, 3}, {2, 3}, {2, 3}, "float16",
         []() {
             return std::make_pair(
                 std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f},
                 std::vector<float>{6.0f, 5.0f, 4.0f, 3.0f, 2.0f, 1.0f});
         }},

        {"FP16_2D_4x8",
         {4, 8}, {4, 8}, {4, 8}, "float16",
         []() {
             return std::make_pair(
                 GenerateRandomData(32, -50.0f, 50.0f, 1100),
                 GenerateRandomData(32, -50.0f, 50.0f, 1101));
         }},

        {"FP16_2D_near_zero_3x4",
         {3, 4}, {3, 4}, {3, 4}, "float16",
         []() {
             return std::make_pair(
                 GenerateRandomData(12, -0.001f, 0.001f, 1200),
                 GenerateRandomData(12, -0.001f, 0.001f, 1201));
         }},

        {"FP16_3D_2x3x4",
         {2, 3, 4}, {2, 3, 4}, {2, 3, 4}, "float16",
         []() {
             return std::make_pair(
                 GenerateRandomData(24, -5.0f, 5.0f, 1300),
                 GenerateRandomData(24, -5.0f, 5.0f, 1301));
         }},

        {"FP16_3D_3x4x5",
         {3, 4, 5}, {3, 4, 5}, {3, 4, 5}, "float16",
         []() {
             return std::make_pair(
                 GenerateRandomData(60, -20.0f, 20.0f, 1400),
                 GenerateRandomData(60, -20.0f, 20.0f, 1401));
         }},

        {"FP16_positive_large_1D_32",
         {32}, {32}, {32}, "float16",
         []() {
             return std::make_pair(
                 GenerateRandomData(32, 10.0f, 100.0f, 1500),
                 GenerateRandomData(32, 10.0f, 100.0f, 1501));
         }},

        {"FP16_negative_large_1D_32",
         {32}, {32}, {32}, "float16",
         []() {
             return std::make_pair(
                 GenerateRandomData(32, -100.0f, -10.0f, 1600),
                 GenerateRandomData(32, -100.0f, -10.0f, 1601));
         }},

        {"FP16_mixed_2x16",
         {2, 16}, {2, 16}, {2, 16}, "float16",
         []() {
             return std::make_pair(
                 GenerateRandomData(32, -50.0f, 50.0f, 1700),
                 GenerateRandomData(32, -50.0f, 50.0f, 1701));
         }},

        // ========================================
        // 迭代二：BF16 用例（新增）
        // ========================================

        {"BF16_1D_small_N8",
         {8}, {8}, {8}, "bfloat16",
         []() {
             return std::make_pair(
                 std::vector<float>{1.0f, 2.0f, -1.0f, 0.0f, 5.0f, -3.0f, 0.5f, -0.5f},
                 std::vector<float>{2.0f, 1.0f, 0.0f, -1.0f, -5.0f, 3.0f, -0.5f, 0.5f});
         }},

        {"BF16_1D_medium_N128",
         {128}, {128}, {128}, "bfloat16",
         []() {
             return std::make_pair(
                 GenerateRandomData(128, -10.0f, 10.0f, 2042),
                 GenerateRandomData(128, -10.0f, 10.0f, 2043));
         }},

        {"BF16_2D_2x3",
         {2, 3}, {2, 3}, {2, 3}, "bfloat16",
         []() {
             return std::make_pair(
                 std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f},
                 std::vector<float>{6.0f, 5.0f, 4.0f, 3.0f, 2.0f, 1.0f});
         }},

        {"BF16_2D_4x8",
         {4, 8}, {4, 8}, {4, 8}, "bfloat16",
         []() {
             return std::make_pair(
                 GenerateRandomData(32, -100.0f, 100.0f, 2100),
                 GenerateRandomData(32, -100.0f, 100.0f, 2101));
         }},

        {"BF16_2D_near_zero_3x4",
         {3, 4}, {3, 4}, {3, 4}, "bfloat16",
         []() {
             return std::make_pair(
                 GenerateRandomData(12, -0.001f, 0.001f, 2200),
                 GenerateRandomData(12, -0.001f, 0.001f, 2201));
         }},

        {"BF16_3D_2x3x4",
         {2, 3, 4}, {2, 3, 4}, {2, 3, 4}, "bfloat16",
         []() {
             return std::make_pair(
                 GenerateRandomData(24, -5.0f, 5.0f, 2300),
                 GenerateRandomData(24, -5.0f, 5.0f, 2301));
         }},

        {"BF16_3D_3x4x5",
         {3, 4, 5}, {3, 4, 5}, {3, 4, 5}, "bfloat16",
         []() {
             return std::make_pair(
                 GenerateRandomData(60, -20.0f, 20.0f, 2400),
                 GenerateRandomData(60, -20.0f, 20.0f, 2401));
         }},

        {"BF16_positive_large_1D_32",
         {32}, {32}, {32}, "bfloat16",
         []() {
             return std::make_pair(
                 GenerateRandomData(32, 10.0f, 1000.0f, 2500),
                 GenerateRandomData(32, 10.0f, 1000.0f, 2501));
         }},

        {"BF16_negative_large_1D_32",
         {32}, {32}, {32}, "bfloat16",
         []() {
             return std::make_pair(
                 GenerateRandomData(32, -1000.0f, -10.0f, 2600),
                 GenerateRandomData(32, -1000.0f, -10.0f, 2601));
         }},

        {"BF16_mixed_2x16",
         {2, 16}, {2, 16}, {2, 16}, "bfloat16",
         []() {
             return std::make_pair(
                 GenerateRandomData(32, -100.0f, 100.0f, 2700),
                 GenerateRandomData(32, -100.0f, 100.0f, 2701));
         }},

        // ========================================
        // 迭代三：广播场景（FP32）
        // ========================================

        // ----- 标量广播 -----
        {"FP32_broadcast_scalar_1_to_8",
         {1}, {8}, {8}, "float32",
         []() {
             return std::make_pair(
                 std::vector<float>{2.0f},
                 std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f});
         }},

        {"FP32_broadcast_8_to_scalar_1",
         {8}, {1}, {8}, "float32",
         []() {
             return std::make_pair(
                 std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f},
                 std::vector<float>{2.0f});
         }},

        // ----- 单维度广播 -----
        {"FP32_broadcast_1xN_to_MxN",
         {1, 4}, {3, 4}, {3, 4}, "float32",
         []() {
             return std::make_pair(
                 std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f},
                 std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f});
         }},

        {"FP32_broadcast_Mx1_to_MxN",
         {3, 1}, {3, 4}, {3, 4}, "float32",
         []() {
             return std::make_pair(
                 std::vector<float>{1.0f, 2.0f, 3.0f},
                 std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f});
         }},

        // ----- 双向广播 -----
        {"FP32_broadcast_Mx1_to_1xN",
         {3, 1}, {1, 4}, {3, 4}, "float32",
         []() {
             return std::make_pair(
                 std::vector<float>{1.0f, 2.0f, 3.0f},
                 std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f});
         }},

        // ----- 维度扩展广播 -----
        {"FP32_broadcast_N_to_MxN",
         {4}, {3, 4}, {3, 4}, "float32",
         []() {
             return std::make_pair(
                 std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f},
                 std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f});
         }},

        {"FP32_broadcast_MxN_to_N",
         {3, 4}, {4}, {3, 4}, "float32",
         []() {
             return std::make_pair(
                 std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f},
                 std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f});
         }},

        // ----- 3D 广播 -----
        {"FP32_broadcast_3D_1x1xN_to_BxMxN",
         {1, 1, 4}, {2, 3, 4}, {2, 3, 4}, "float32",
         []() {
             return std::make_pair(
                 std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f},
                 GenerateRandomData(24, -5.0f, 5.0f, 3000));
         }},

        {"FP32_broadcast_3D_Bx1x1_to_BxMxN",
         {2, 1, 1}, {2, 3, 4}, {2, 3, 4}, "float32",
         []() {
             return std::make_pair(
                 std::vector<float>{1.0f, 2.0f},
                 GenerateRandomData(24, -5.0f, 5.0f, 3001));
         }},

        // ========================================
        // 迭代三：广播场景（FP16）
        // ========================================

        {"FP16_broadcast_scalar_1_to_8",
         {1}, {8}, {8}, "float16",
         []() {
             return std::make_pair(
                 std::vector<float>{2.0f},
                 std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f});
         }},

        {"FP16_broadcast_1xN_to_MxN",
         {1, 4}, {3, 4}, {3, 4}, "float16",
         []() {
             return std::make_pair(
                 std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f},
                 GenerateRandomData(12, -10.0f, 10.0f, 3100));
         }},

        {"FP16_broadcast_Mx1_to_1xN",
         {3, 1}, {1, 4}, {3, 4}, "float16",
         []() {
             return std::make_pair(
                 std::vector<float>{1.0f, 2.0f, 3.0f},
                 std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f});
         }},

        {"FP16_broadcast_N_to_MxN",
         {4}, {3, 4}, {3, 4}, "float16",
         []() {
             return std::make_pair(
                 std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f},
                 GenerateRandomData(12, -10.0f, 10.0f, 3101));
         }},

        // ========================================
        // 迭代三：广播场景（BF16）
        // ========================================

        {"BF16_broadcast_scalar_1_to_8",
         {1}, {8}, {8}, "bfloat16",
         []() {
             return std::make_pair(
                 std::vector<float>{2.0f},
                 std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f});
         }},

        {"BF16_broadcast_1xN_to_MxN",
         {1, 4}, {3, 4}, {3, 4}, "bfloat16",
         []() {
             return std::make_pair(
                 std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f},
                 GenerateRandomData(12, -10.0f, 10.0f, 3200));
         }},

        {"BF16_broadcast_Mx1_to_1xN",
         {3, 1}, {1, 4}, {3, 4}, "bfloat16",
         []() {
             return std::make_pair(
                 std::vector<float>{1.0f, 2.0f, 3.0f},
                 std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f});
         }},

        // ========================================
        // 迭代三：边界场景（特殊值）
        // ========================================

        {"FP32_special_inf_inf",
         {4}, {4}, {4}, "float32",
         []() {
             float inf = std::numeric_limits<float>::infinity();
             return std::make_pair(
                 std::vector<float>{inf, -inf, inf, -inf},
                 std::vector<float>{inf, -inf, -inf, 5.0f});
         }},

        {"FP32_special_nan",
         {4}, {4}, {4}, "float32",
         []() {
             float nan = std::numeric_limits<float>::quiet_NaN();
             return std::make_pair(
                 std::vector<float>{nan, 1.0f, nan, 2.0f},
                 std::vector<float>{1.0f, nan, nan, 3.0f});
         }},

        {"FP16_special_inf_broadcast",
         {1}, {4}, {4}, "float16",
         []() {
             float inf = std::numeric_limits<float>::infinity();
             return std::make_pair(
                 std::vector<float>{inf},
                 std::vector<float>{1.0f, 2.0f, -inf, 4.0f});
         }},

        {"BF16_special_nan_broadcast",
         {1}, {4}, {4}, "bfloat16",
         []() {
             float nan = std::numeric_limits<float>::quiet_NaN();
             return std::make_pair(
                 std::vector<float>{nan},
                 std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f});
         }},

        // ========================================
        // 迭代三：边界场景（极值）
        // ========================================

        {"FP16_boundary_max",
         {4}, {4}, {4}, "float16",
         []() {
             return std::make_pair(
                 std::vector<float>{65504.0f, 65504.0f, -65504.0f, -65504.0f},
                 std::vector<float>{65504.0f, -65504.0f, 65504.0f, -65504.0f});
         }},

        {"FP16_boundary_min_normal",
         {4}, {4}, {4}, "float16",
         []() {
             return std::make_pair(
                 std::vector<float>{6.103515625e-05f, -6.103515625e-05f, 6.103515625e-05f, -6.103515625e-05f},
                 std::vector<float>{6.103515625e-05f, 6.103515625e-05f, -6.103515625e-05f, -6.103515625e-05f});
         }},

        {"FP32_boundary_max",
         {4}, {4}, {4}, "float32",
         []() {
             float max_val = 3.4028235e+38f;
             return std::make_pair(
                 std::vector<float>{max_val, max_val, -max_val, -max_val},
                 std::vector<float>{max_val, -max_val, max_val, -max_val});
         }},

        {"BF16_boundary_max",
         {4}, {4}, {4}, "bfloat16",
         []() {
             float max_val = 3.3895313892515355e+38f;
             return std::make_pair(
                 std::vector<float>{max_val, max_val, -max_val, -max_val},
                 std::vector<float>{max_val, -max_val, max_val, -max_val});
         }},

        // ========================================
        // 迭代三：边界场景（空tensor和大shape）
        // ========================================

        {"FP32_large_shape_broadcast",
         {1, 128}, {64, 128}, {64, 128}, "float32",
         []() {
             return std::make_pair(
                 GenerateRandomData(128, -10.0f, 10.0f, 4000),
                 GenerateRandomData(8192, -10.0f, 10.0f, 4001));
         }},

        {"FP16_large_shape_broadcast",
         {1, 1, 64}, {8, 16, 64}, {8, 16, 64}, "float16",
         []() {
             return std::make_pair(
                 GenerateRandomData(64, -5.0f, 5.0f, 4100),
                 GenerateRandomData(8192, -5.0f, 5.0f, 4101));
         }},
    };
}

// ============================================================================
// Main function
// ============================================================================

int main(int argc, char* argv[]) {
    LOG_PRINT("\n========================================");
    LOG_PRINT("LogAddExp ST Test - Iteration 1 + 2 + 3");
    LOG_PRINT("  dtype: fp32, fp16, bf16");
    LOG_PRINT("  shape: same shape + broadcast");
    LOG_PRINT("  boundary: special values + extreme values");
    LOG_PRINT("========================================");

#ifdef USE_MOCK_ACLNN
    LOG_PRINT("Mode: Mock (CPU golden)");
#else
    LOG_PRINT("Mode: Real (NPU)");
#endif

    // Step 1: CPU golden self-test
    if (!TestGoldenCorrectness()) {
        LOG_PRINT("\nERROR: CPU Golden self-test failed! Aborting.");
        return 1;
    }

    // Step 2: Run test cases
    int passed = 0, failed = 0;

#ifndef USE_MOCK_ACLNN
    // 支持通过环境变量 ASCEND_DEVICE_ID 指定设备，默认为 0
    int32_t deviceId = 0;
    const char* devIdEnv = getenv("ASCEND_DEVICE_ID");
    if (devIdEnv != nullptr) {
        deviceId = atoi(devIdEnv);
    }
    LOG_PRINT("Using device ID: %d", deviceId);
    aclrtStream stream;
    aclInit(nullptr);
    auto setDevRet = aclrtSetDevice(deviceId);
    if (setDevRet != ACL_SUCCESS) {
        LOG_PRINT("aclrtSetDevice(%d) failed: %d", deviceId, setDevRet);
        return 1;
    }
    aclrtCreateStream(&stream);
#endif

    LOG_PRINT("\nRunning test cases...");

    auto test_cases = GetTestCases();

    for (const auto& tc : test_cases) {
        LOG_PRINT("\n--- Test: %s ---", tc.name);

        auto [x_data, y_data] = tc.gen_data();

#ifdef USE_MOCK_ACLNN
        if (RunTest(x_data, y_data, tc.x_shape, tc.y_shape, tc.out_shape, tc.dtype)) {
            passed++;
        } else {
            failed++;
        }
#else
        // Map dtype string to aclDataType
        aclDataType acl_dtype = ACL_FLOAT;
        if (strcmp(tc.dtype, "float16") == 0) {
            acl_dtype = ACL_FLOAT16;
        } else if (strcmp(tc.dtype, "bfloat16") == 0) {
            acl_dtype = ACL_BF16;
        }

        if (RunTest(x_data, y_data, tc.x_shape, tc.y_shape, tc.out_shape, acl_dtype, stream, tc.dtype)) {
            passed++;
        } else {
            failed++;
        }
#endif
    }

#ifndef USE_MOCK_ACLNN
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
#endif

    LOG_PRINT("\n========================================");
    LOG_PRINT("Test Report - Iteration 1 + 2 + 3");
    LOG_PRINT("========================================");
    LOG_PRINT("Total:  %d", passed + failed);
    LOG_PRINT("Passed: %d", passed);
    LOG_PRINT("Failed: %d", failed);
    LOG_PRINT("========================================\n");

    return failed == 0 ? 0 : 1;
}
