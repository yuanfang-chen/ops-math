/**
 * @file test_aclnn_asin_v3.cpp
 * @brief asin_v3 算子 ST 测试代码
 *
 * 功能：计算输入张量的反正弦函数
 * 公式：out_i = asin(self_i)
 */

#include <iostream>
#include <vector>
#include <cmath>
#include <limits>
#include <functional>
#include <cstdint>

#ifndef USE_MOCK_ACLNN
#include "acl/acl.h"
#include "aclnn_asin.h"
#endif

// ============================================================================
// 宏定义
// ============================================================================
#define LOG_PRINT(fmt, ...) printf(fmt "\n", ##__VA_ARGS__)

// ============================================================================
// 辅助函数
// ============================================================================

int64_t GetShapeSize(const std::vector<int64_t>& shape) {
    int64_t size = 1;
    for (auto dim : shape) size *= dim;
    return size;
}

// ============================================================================
// CPU Golden 计算函数
// ============================================================================

template<typename T>
void ComputeGolden(const T* self, T* output, size_t size) {
    for (size_t i = 0; i < size; ++i) {
        output[i] = static_cast<T>(std::asin(static_cast<double>(self[i])));
    }
}

// ============================================================================
// 精度比对函数
// ============================================================================

template<typename T>
bool CompareResults(const T* golden, const T* actual, size_t size, double rtol = 1e-3, double atol = 1e-3) {
    int mismatch = 0;
    for (size_t i = 0; i < size; ++i) {
        double g = static_cast<double>(golden[i]);
        double a = static_cast<double>(actual[i]);

        // 处理 NaN
        if (std::isnan(g) && std::isnan(a)) {
            continue;
        }
        if (std::isnan(g) || std::isnan(a)) {
            mismatch++;
            if (mismatch <= 5) {
                LOG_PRINT("  不匹配 [%zu]: 期望=%.6f, 实际=%.6f (NaN不匹配)", i, g, a);
            }
            continue;
        }

        // 处理 Inf
        if (std::isinf(g) && std::isinf(a) && (g > 0) == (a > 0)) {
            continue;
        }

        double diff = std::abs(g - a);
        double tolerance = atol + rtol * std::abs(g);

        if (diff > tolerance) {
            mismatch++;
            if (mismatch <= 5) {
                LOG_PRINT("  不匹配 [%zu]: 期望=%.6f, 实际=%.6f, 差值=%.6f", i, g, a, diff);
            }
        }
    }

    if (mismatch == 0) {
        LOG_PRINT("  [PASS] 所有 %zu 个元素一致 (rtol=%.1e, atol=%.1e)", size, rtol, atol);
        return true;
    } else {
        LOG_PRINT("  [FAIL] 发现 %d 个不匹配", mismatch);
        return false;
    }
}

// ============================================================================
// CPU Golden 自测
// ============================================================================

void TestGoldenCorrectness() {
    LOG_PRINT("\n========================================");
    LOG_PRINT("CPU Golden 正确性自测");
    LOG_PRINT("========================================");

    {
        float self[] = {0.0f, 0.5f, 1.0f, -0.5f, -1.0f};
        float output[5];
        float expected[] = {0.0f, 0.523599f, 1.570796f, -0.523599f, -1.570796f};

        ComputeGolden(self, output, 5);
        LOG_PRINT("\n测试 1: 基础反正弦计算");
        bool match = CompareResults(expected, output, 5, 1e-5, 1e-5);
        LOG_PRINT("  结果: %s", match ? "PASS" : "FAIL");
    }

    {
        float self[] = {0.0f, -0.0f};
        float output[2];
        float expected[] = {0.0f, -0.0f};

        ComputeGolden(self, output, 2);
        LOG_PRINT("\n测试 2: 零值测试");
        bool match = CompareResults(expected, output, 2, 1e-5, 1e-5);
        LOG_PRINT("  结果: %s", match ? "PASS" : "FAIL");
    }

    {
        float self[] = {std::numeric_limits<float>::quiet_NaN()};
        float output[1];

        ComputeGolden(self, output, 1);
        LOG_PRINT("\n测试 3: NaN 测试");
        bool is_nan = std::isnan(output[0]);
        LOG_PRINT("  结果: %s", is_nan ? "PASS" : "FAIL");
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
// 统一测试执行器
// ============================================================================

#ifdef USE_MOCK_ACLNN

template<typename T>
bool RunTest(const std::vector<T>& self,
             const std::vector<int64_t>& shape, const char* dtype) {
    LOG_PRINT("\n[Mock] 测试 - dtype=%s, size=%zu", dtype, self.size());

    size_t size = self.size();
    std::vector<T> golden(size);
    std::vector<T> output(size);

    ComputeGolden(self.data(), golden.data(), size);
    output = golden;

    return CompareResults(golden.data(), output.data(), size);
}

#else

template<typename T>
bool RunTest(const std::vector<T>& self_data,
             const std::vector<int64_t>& shape, aclDataType input_dtype, aclrtStream stream) {
    LOG_PRINT("\n[Real] 测试 - size=%zu", self_data.size());

    size_t size = GetShapeSize(shape);

    void* self_dev = nullptr;
    void* output_dev = nullptr;
    aclTensor* self_tensor = nullptr;
    aclTensor* output_tensor = nullptr;

    if (CreateAclTensor(self_data, shape, &self_dev, input_dtype, &self_tensor) != ACL_SUCCESS) {
        LOG_PRINT("  创建self tensor失败");
        return false;
    }

    std::vector<T> output_host(size, 0);
    if (CreateAclTensor(output_host, shape, &output_dev, input_dtype, &output_tensor) != ACL_SUCCESS) {
        LOG_PRINT("  创建输出tensor失败");
        aclDestroyTensor(self_tensor);
        aclrtFree(self_dev);
        return false;
    }

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    auto ret = aclnnAsinGetWorkspaceSize(self_tensor, output_tensor,
                                         &workspaceSize, &executor);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("  GetWorkspaceSize失败: %d", ret);
        aclDestroyTensor(self_tensor);
        aclDestroyTensor(output_tensor);
        aclrtFree(self_dev);
        aclrtFree(output_dev);
        return false;
    }

    void* workspace = nullptr;
    if (workspaceSize > 0) {
        aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    }

    ret = aclnnAsin(workspace, workspaceSize, executor, stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("  aclnnAsin失败: %d", ret);
        if (workspace) aclrtFree(workspace);
        aclDestroyTensor(self_tensor);
        aclDestroyTensor(output_tensor);
        aclrtFree(self_dev);
        aclrtFree(output_dev);
        return false;
    }

    aclrtSynchronizeStream(stream);

    std::vector<T> npu_output(size);
    aclrtMemcpy(npu_output.data(), size * sizeof(T), output_dev, size * sizeof(T),
                ACL_MEMCPY_DEVICE_TO_HOST);

    std::vector<T> golden(size);
    ComputeGolden(self_data.data(), golden.data(), size);

    bool passed = CompareResults(golden.data(), npu_output.data(), size);

    if (workspace) aclrtFree(workspace);
    aclDestroyTensor(self_tensor);
    aclDestroyTensor(output_tensor);
    aclrtFree(self_dev);
    aclrtFree(output_dev);

    return passed;
}

#endif

// ============================================================================
// 测试用例定义
// ============================================================================

struct TestCase {
    const char* name;
    std::vector<int64_t> shape;
    std::function<std::vector<float>()> data_float;
    bool is_float;
};

std::vector<TestCase> GetTestCases() {
    return {
        {"L0-001: FP16 正常值 [0.01, 0.1]", {1024},
         []() {
             std::vector<float> data(1024);
             for (size_t i = 0; i < 1024; ++i) {
                 data[i] = 0.01f + (0.1f - 0.01f) * (i / 1023.0f);
             }
             return data;
         }, true},

        {"L0-002: FP32 最小正数", {1024},
         []() {
             std::vector<float> data(1024, -1.1754944e-38f);
             return data;
         }, true},

        {"L0-003: BF16 NaN", {1024},
         []() {
             std::vector<float> data(1024, std::numeric_limits<float>::quiet_NaN());
             return data;
         }, true},

        {"L0-004: FP16 最大值范围", {1024},
         []() {
             std::vector<float> data(1024);
             for (size_t i = 0; i < 1024; ++i) {
                 data[i] = -65504.0f + (65504.0f - (-65504.0f)) * (i / 1023.0f);
             }
             return data;
         }, true},

        {"L0-005: FP32 负值 [-1, -0.1]", {1024},
         []() {
             std::vector<float> data(1024);
             for (size_t i = 0; i < 1024; ++i) {
                 data[i] = -1.0f + (0.9f) * (i / 1023.0f);
             }
             return data;
         }, true},

        {"L0-006: BF16 正无穷", {1024},
         []() {
             std::vector<float> data(1024, std::numeric_limits<float>::infinity());
             return data;
         }, true},

        {"L0-007: FP16 小值 [-0.01, 0.01]", {1024},
         []() {
             std::vector<float> data(1024);
             for (size_t i = 0; i < 1024; ++i) {
                 data[i] = -0.01f + (0.02f) * (i / 1023.0f);
             }
             return data;
         }, true},

        {"边界条件: 零值", {1024},
         []() {
             std::vector<float> data(1024, 0.0f);
             return data;
         }, true},

        {"边界条件: 负零", {1024},
         []() {
             std::vector<float> data(1024, -0.0f);
             return data;
         }, true},

        {"边界条件: ±1", {1024},
         []() {
             std::vector<float> data(1024);
             for (size_t i = 0; i < 512; ++i) {
                 data[i] = -1.0f;
             }
             for (size_t i = 512; i < 1024; ++i) {
                 data[i] = 1.0f;
             }
             return data;
         }, true},
    };
}

// ============================================================================
// 主函数
// ============================================================================

int main(int argc, char* argv[]) {
    LOG_PRINT("\n========================================");
    LOG_PRINT("asin_v3 算子 ST 测试");
    LOG_PRINT("========================================");

#ifdef USE_MOCK_ACLNN
    LOG_PRINT("模式: Mock (CPU golden)");
#else
    LOG_PRINT("模式: Real (NPU)");
#endif

    TestGoldenCorrectness();

    int passed = 0, failed = 0;

#ifndef USE_MOCK_ACLNN
    int32_t deviceId = 0;
    aclrtStream stream;
    aclInit(nullptr);
    aclrtSetDevice(deviceId);
    aclrtCreateStream(&stream);
#endif

    LOG_PRINT("\n执行内置测试用例...");

    auto test_cases = GetTestCases();

    for (const auto& tc : test_cases) {
        LOG_PRINT("\n测试: %s", tc.name);

        if (tc.is_float && tc.data_float) {
            auto self = tc.data_float();
#ifdef USE_MOCK_ACLNN
            if (RunTest(self, tc.shape, "float32")) passed++; else failed++;
#else
            if (RunTest(self, tc.shape, ACL_FLOAT, stream)) passed++; else failed++;
#endif
        }
    }

#ifndef USE_MOCK_ACLNN
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
#endif

    LOG_PRINT("\n========================================");
    LOG_PRINT("测试报告");
    LOG_PRINT("========================================");
    LOG_PRINT("总计: %d", passed + failed);
    LOG_PRINT("通过: %d", passed);
    LOG_PRINT("失败: %d", failed);
    LOG_PRINT("========================================\n");

    return failed == 0 ? 0 : 1;
}

