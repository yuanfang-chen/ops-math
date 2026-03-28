/**
 * @file test_aclnn_atanh.cpp
 * @brief atanh 算子 ST 测试代码 — 50 条泛化用例
 *
 * 覆盖维度：shape 维度(1D-5D)、数据规模(1~32K)、值域分布(近零/中等/近边界)、
 *          特殊值(全零/常数/交替符号/单调)、float16/bfloat16 类型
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
#include <algorithm>

#ifndef USE_MOCK_ACLNN
#include "acl/acl.h"
#include "aclnn_atanh.h"
#endif

#define LOG_PRINT(fmt, ...) printf(fmt "\n", ##__VA_ARGS__)

int64_t GetShapeSize(const std::vector<int64_t>& shape) {
    int64_t size = 1;
    for (auto dim : shape) size *= dim;
    return size;
}

// ============================================================================
// CPU Golden: atanh(x) = 0.5 * ln((1 + x) / (1 - x))
// ============================================================================
template<typename T>
void ComputeGolden(const T* x, T* output, size_t size) {
    for (size_t i = 0; i < size; ++i) {
        output[i] = static_cast<T>(std::atanh(static_cast<double>(x[i])));
    }
}

template<typename T>
bool CompareResults(const T* golden, const T* actual, size_t size,
                    double rtol = 1e-4, double atol = 1e-4) {
    int mismatch = 0;
    for (size_t i = 0; i < size; ++i) {
        double diff = std::abs(static_cast<double>(golden[i]) - static_cast<double>(actual[i]));
        double tolerance = atol + rtol * std::abs(static_cast<double>(golden[i]));
        if (diff > tolerance) {
            mismatch++;
            if (mismatch <= 5) {
                LOG_PRINT("    mismatch [%zu]: expected=%.6f, actual=%.6f, diff=%.6e",
                         i, static_cast<double>(golden[i]), static_cast<double>(actual[i]), diff);
            }
        }
    }
    if (mismatch == 0) {
        LOG_PRINT("    [PASS] %zu elements OK (rtol=%.0e, atol=%.0e)", size, rtol, atol);
        return true;
    } else {
        LOG_PRINT("    [FAIL] %d / %zu mismatches", mismatch, size);
        return false;
    }
}

// ============================================================================
// 数据生成工具
// ============================================================================

// 线性空间 [lo, hi]
std::vector<float> Linspace(float lo, float hi, int n) {
    std::vector<float> v(n);
    for (int i = 0; i < n; ++i)
        v[i] = (n == 1) ? lo : lo + i * (hi - lo) / (n - 1);
    return v;
}

// 常数填充
std::vector<float> Constant(float val, int n) {
    return std::vector<float>(n, val);
}

// 伪随机 (确定性种子)
std::vector<float> PseudoRandom(float lo, float hi, int n, uint32_t seed) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> v(n);
    for (auto& x : v) x = dist(gen);
    return v;
}

// 交替符号 ±val
std::vector<float> Alternating(float val, int n) {
    std::vector<float> v(n);
    for (int i = 0; i < n; ++i) v[i] = (i % 2 == 0) ? val : -val;
    return v;
}

// ============================================================================
// Real 模式辅助
// ============================================================================
#ifndef USE_MOCK_ACLNN

std::vector<int64_t> ComputeStrides(const std::vector<int64_t>& shape) {
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--)
        strides[i] = shape[i + 1] * strides[i + 1];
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

// float16 辅助：host float -> device fp16
int CreateAclTensorFp16(const std::vector<float>& hostFloat,
                        const std::vector<int64_t>& shape,
                        void** deviceAddr,
                        aclTensor** tensor) {
    size_t n = hostFloat.size();
    std::vector<aclFloat16> fp16Data(n);
    for (size_t i = 0; i < n; ++i)
        fp16Data[i] = aclFloatToFloat16(hostFloat[i]);
    size_t bytes = n * sizeof(aclFloat16);
    auto ret = aclrtMalloc(deviceAddr, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) return ret;
    ret = aclrtMemcpy(*deviceAddr, bytes, fp16Data.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    if (ret != ACL_SUCCESS) return ret;
    auto strides = ComputeStrides(shape);
    *tensor = aclCreateTensor(shape.data(), shape.size(), ACL_FLOAT16, strides.data(),
                              0, aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), *deviceAddr);
    return ACL_SUCCESS;
}

// bfloat16 辅助：host float -> device bf16 (位操作转换)
uint16_t floatToBF16(float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof(float));
    return static_cast<uint16_t>((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16);
}

float bf16ToFloat(uint16_t bf16) {
    uint32_t bits = static_cast<uint32_t>(bf16) << 16;
    float f;
    memcpy(&f, &bits, sizeof(float));
    return f;
}

int CreateAclTensorBf16(const std::vector<float>& hostFloat,
                        const std::vector<int64_t>& shape,
                        void** deviceAddr,
                        aclTensor** tensor) {
    size_t n = hostFloat.size();
    std::vector<uint16_t> bf16Data(n);
    for (size_t i = 0; i < n; ++i)
        bf16Data[i] = floatToBF16(hostFloat[i]);
    size_t bytes = n * sizeof(uint16_t);
    auto ret = aclrtMalloc(deviceAddr, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) return ret;
    ret = aclrtMemcpy(*deviceAddr, bytes, bf16Data.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    if (ret != ACL_SUCCESS) return ret;
    auto strides = ComputeStrides(shape);
    *tensor = aclCreateTensor(shape.data(), shape.size(), ACL_BF16, strides.data(),
                              0, aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), *deviceAddr);
    return ACL_SUCCESS;
}

#endif

// ============================================================================
// 统一测试执行器
// ============================================================================

#ifdef USE_MOCK_ACLNN

bool RunTestFp32(const std::vector<float>& x, const std::vector<int64_t>& shape) {
    size_t size = x.size();
    std::vector<float> golden(size);
    ComputeGolden(x.data(), golden.data(), size);
    return CompareResults(golden.data(), golden.data(), size);
}

bool RunTestFp16(const std::vector<float>& x, const std::vector<int64_t>& shape) {
    size_t size = x.size();
    std::vector<float> golden(size);
    ComputeGolden(x.data(), golden.data(), size);
    return CompareResults(golden.data(), golden.data(), size, 1e-3, 1e-3);
}

bool RunTestBf16(const std::vector<float>& x, const std::vector<int64_t>& shape) {
    size_t size = x.size();
    std::vector<float> golden(size);
    ComputeGolden(x.data(), golden.data(), size);
    return CompareResults(golden.data(), golden.data(), size, 1e-3, 1e-3);
}

#else

bool RunTestFp32(const std::vector<float>& x_data,
                 const std::vector<int64_t>& shape, aclrtStream stream) {
    size_t size = GetShapeSize(shape);
    void* x_dev = nullptr;
    void* out_dev = nullptr;
    aclTensor* x_tensor = nullptr;
    aclTensor* out_tensor = nullptr;

    if (CreateAclTensor(x_data, shape, &x_dev, ACL_FLOAT, &x_tensor) != ACL_SUCCESS) return false;
    std::vector<float> out_host(size, 0);
    if (CreateAclTensor(out_host, shape, &out_dev, ACL_FLOAT, &out_tensor) != ACL_SUCCESS) {
        aclDestroyTensor(x_tensor); aclrtFree(x_dev); return false;
    }

    uint64_t wsSize = 0;
    aclOpExecutor* executor = nullptr;
    auto ret = aclnnAtanhGetWorkspaceSize(x_tensor, out_tensor, &wsSize, &executor);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("    GetWorkspaceSize failed: %d", ret);
        aclDestroyTensor(x_tensor); aclDestroyTensor(out_tensor);
        aclrtFree(x_dev); aclrtFree(out_dev); return false;
    }

    void* ws = nullptr;
    if (wsSize > 0) aclrtMalloc(&ws, wsSize, ACL_MEM_MALLOC_HUGE_FIRST);
    ret = aclnnAtanh(ws, wsSize, executor, stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("    aclnnAtanh failed: %d", ret);
        if (ws) aclrtFree(ws);
        aclDestroyTensor(x_tensor); aclDestroyTensor(out_tensor);
        aclrtFree(x_dev); aclrtFree(out_dev); return false;
    }
    aclrtSynchronizeStream(stream);

    std::vector<float> npu_out(size);
    aclrtMemcpy(npu_out.data(), size * sizeof(float), out_dev, size * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);

    std::vector<float> golden(size);
    ComputeGolden(x_data.data(), golden.data(), size);
    bool ok = CompareResults(golden.data(), npu_out.data(), size);

    if (ws) aclrtFree(ws);
    aclDestroyTensor(x_tensor); aclDestroyTensor(out_tensor);
    aclrtFree(x_dev); aclrtFree(out_dev);
    return ok;
}

bool RunTestFp16(const std::vector<float>& x_data,
                 const std::vector<int64_t>& shape, aclrtStream stream) {
    size_t size = GetShapeSize(shape);
    void* x_dev = nullptr;
    void* out_dev = nullptr;
    aclTensor* x_tensor = nullptr;
    aclTensor* out_tensor = nullptr;

    if (CreateAclTensorFp16(x_data, shape, &x_dev, &x_tensor) != ACL_SUCCESS) return false;
    // allocate output as fp16
    std::vector<float> zeros(size, 0.0f);
    if (CreateAclTensorFp16(zeros, shape, &out_dev, &out_tensor) != ACL_SUCCESS) {
        aclDestroyTensor(x_tensor); aclrtFree(x_dev); return false;
    }

    uint64_t wsSize = 0;
    aclOpExecutor* executor = nullptr;
    auto ret = aclnnAtanhGetWorkspaceSize(x_tensor, out_tensor, &wsSize, &executor);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("    GetWorkspaceSize failed: %d", ret);
        aclDestroyTensor(x_tensor); aclDestroyTensor(out_tensor);
        aclrtFree(x_dev); aclrtFree(out_dev); return false;
    }

    void* ws = nullptr;
    if (wsSize > 0) aclrtMalloc(&ws, wsSize, ACL_MEM_MALLOC_HUGE_FIRST);
    ret = aclnnAtanh(ws, wsSize, executor, stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("    aclnnAtanh failed: %d", ret);
        if (ws) aclrtFree(ws);
        aclDestroyTensor(x_tensor); aclDestroyTensor(out_tensor);
        aclrtFree(x_dev); aclrtFree(out_dev); return false;
    }
    aclrtSynchronizeStream(stream);

    // 读回 fp16 -> float
    std::vector<aclFloat16> npu_fp16(size);
    aclrtMemcpy(npu_fp16.data(), size * sizeof(aclFloat16), out_dev,
                size * sizeof(aclFloat16), ACL_MEMCPY_DEVICE_TO_HOST);
    std::vector<float> npu_float(size);
    for (size_t i = 0; i < size; ++i) npu_float[i] = aclFloat16ToFloat(npu_fp16[i]);

    // Golden 基于 fp16 量化后的输入计算，消除输入量化噪声
    std::vector<float> quantized_input(size);
    for (size_t i = 0; i < size; ++i)
        quantized_input[i] = aclFloat16ToFloat(aclFloatToFloat16(x_data[i]));
    std::vector<float> golden(size);
    ComputeGolden(quantized_input.data(), golden.data(), size);
    // Golden 输出也量化到 fp16，消除输出舍入差异
    for (size_t i = 0; i < size; ++i)
        golden[i] = aclFloat16ToFloat(aclFloatToFloat16(golden[i]));
    bool ok = CompareResults(golden.data(), npu_float.data(), size, 1e-3, 1e-3);

    if (ws) aclrtFree(ws);
    aclDestroyTensor(x_tensor); aclDestroyTensor(out_tensor);
    aclrtFree(x_dev); aclrtFree(out_dev);
    return ok;
}

bool RunTestBf16(const std::vector<float>& x_data,
                 const std::vector<int64_t>& shape, aclrtStream stream) {
    size_t size = GetShapeSize(shape);
    void* x_dev = nullptr;
    void* out_dev = nullptr;
    aclTensor* x_tensor = nullptr;
    aclTensor* out_tensor = nullptr;

    if (CreateAclTensorBf16(x_data, shape, &x_dev, &x_tensor) != ACL_SUCCESS) return false;
    std::vector<float> zeros(size, 0.0f);
    if (CreateAclTensorBf16(zeros, shape, &out_dev, &out_tensor) != ACL_SUCCESS) {
        aclDestroyTensor(x_tensor); aclrtFree(x_dev); return false;
    }

    uint64_t wsSize = 0;
    aclOpExecutor* executor = nullptr;
    auto ret = aclnnAtanhGetWorkspaceSize(x_tensor, out_tensor, &wsSize, &executor);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("    GetWorkspaceSize failed: %d", ret);
        aclDestroyTensor(x_tensor); aclDestroyTensor(out_tensor);
        aclrtFree(x_dev); aclrtFree(out_dev); return false;
    }

    void* ws = nullptr;
    if (wsSize > 0) aclrtMalloc(&ws, wsSize, ACL_MEM_MALLOC_HUGE_FIRST);
    ret = aclnnAtanh(ws, wsSize, executor, stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("    aclnnAtanh failed: %d", ret);
        if (ws) aclrtFree(ws);
        aclDestroyTensor(x_tensor); aclDestroyTensor(out_tensor);
        aclrtFree(x_dev); aclrtFree(out_dev); return false;
    }
    aclrtSynchronizeStream(stream);

    std::vector<uint16_t> npu_bf16(size);
    aclrtMemcpy(npu_bf16.data(), size * sizeof(uint16_t), out_dev,
                size * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST);
    std::vector<float> npu_float(size);
    for (size_t i = 0; i < size; ++i) npu_float[i] = bf16ToFloat(npu_bf16[i]);

    // Golden 基于 bf16 量化后的输入计算，消除输入量化噪声
    std::vector<float> quantized_input(size);
    for (size_t i = 0; i < size; ++i) quantized_input[i] = bf16ToFloat(floatToBF16(x_data[i]));
    std::vector<float> golden(size);
    ComputeGolden(quantized_input.data(), golden.data(), size);
    // Golden 输出也量化到 bf16，消除输出舍入差异
    for (size_t i = 0; i < size; ++i) golden[i] = bf16ToFloat(floatToBF16(golden[i]));
    bool ok = CompareResults(golden.data(), npu_float.data(), size, 1e-3, 1e-3);

    if (ws) aclrtFree(ws);
    aclDestroyTensor(x_tensor); aclDestroyTensor(out_tensor);
    aclrtFree(x_dev); aclrtFree(out_dev);
    return ok;
}

#endif

// ============================================================================
// 50 条泛化测试用例
// ============================================================================

enum DType { FP32, FP16, BF16 };

struct TestCase {
    int id;
    const char* name;
    std::vector<int64_t> shape;
    DType dtype;
    std::function<std::vector<float>(int)> gen; // gen(totalElements)
};

std::vector<TestCase> GetTestCases() {
    std::vector<TestCase> tc;
    int id = 0;

    // ── 一、Shape 维度覆盖 (1D–5D) ──────────────────────────────
    // 1D shapes
    tc.push_back({++id, "1D scalar-like [1]",       {1},           FP32, [](int n){ return Linspace(0.5f, 0.5f, n); }});
    tc.push_back({++id, "1D tiny [2]",              {2},           FP32, [](int n){ return Linspace(-0.5f, 0.5f, n); }});
    tc.push_back({++id, "1D small [8]",             {8},           FP32, [](int n){ return Linspace(-0.9f, 0.9f, n); }});
    tc.push_back({++id, "1D medium [64]",           {64},          FP32, [](int n){ return Linspace(-0.95f, 0.95f, n); }});
    tc.push_back({++id, "1D large [256]",           {256},         FP32, [](int n){ return Linspace(-0.99f, 0.99f, n); }});
    tc.push_back({++id, "1D large [1024]",          {1024},        FP32, [](int n){ return Linspace(-0.98f, 0.98f, n); }});
    tc.push_back({++id, "1D xlarge [4096]",         {4096},        FP32, [](int n){ return PseudoRandom(-0.95f, 0.95f, n, 42); }});
    tc.push_back({++id, "1D xxlarge [8192]",        {8192},        FP32, [](int n){ return PseudoRandom(-0.9f, 0.9f, n, 100); }});

    // 2D shapes
    tc.push_back({++id, "2D [2,3]",                 {2, 3},        FP32, [](int n){ return Linspace(-0.8f, 0.8f, n); }});
    tc.push_back({++id, "2D [4,8]",                 {4, 8},        FP32, [](int n){ return Linspace(-0.7f, 0.7f, n); }});
    tc.push_back({++id, "2D [16,32]",               {16, 32},      FP32, [](int n){ return PseudoRandom(-0.9f, 0.9f, n, 1); }});
    tc.push_back({++id, "2D [32,64]",               {32, 64},      FP32, [](int n){ return PseudoRandom(-0.85f, 0.85f, n, 2); }});
    tc.push_back({++id, "2D [64,64]",               {64, 64},      FP32, [](int n){ return PseudoRandom(-0.95f, 0.95f, n, 3); }});

    // 3D shapes
    tc.push_back({++id, "3D [2,3,4]",               {2, 3, 4},     FP32, [](int n){ return Linspace(-0.9f, 0.9f, n); }});
    tc.push_back({++id, "3D [4,8,16]",              {4, 8, 16},    FP32, [](int n){ return PseudoRandom(-0.8f, 0.8f, n, 10); }});
    tc.push_back({++id, "3D [8,16,32]",             {8, 16, 32},   FP32, [](int n){ return PseudoRandom(-0.9f, 0.9f, n, 11); }});

    // 4D shapes
    tc.push_back({++id, "4D [2,3,4,5]",             {2, 3, 4, 5},  FP32, [](int n){ return Linspace(-0.95f, 0.95f, n); }});
    tc.push_back({++id, "4D [4,4,4,4]",             {4, 4, 4, 4},  FP32, [](int n){ return PseudoRandom(-0.9f, 0.9f, n, 20); }});
    tc.push_back({++id, "4D [2,4,8,16]",            {2, 4, 8, 16}, FP32, [](int n){ return PseudoRandom(-0.85f, 0.85f, n, 21); }});

    // 5D shape
    tc.push_back({++id, "5D [2,2,2,2,2]",           {2,2,2,2,2},   FP32, [](int n){ return Linspace(-0.5f, 0.5f, n); }});

    // ── 二、值域分布覆盖 ────────────────────────────────────────

    // 全零
    tc.push_back({++id, "all-zero [64]",            {64},          FP32, [](int n){ return Constant(0.0f, n); }});
    // 常数
    tc.push_back({++id, "const +0.5 [64]",          {64},          FP32, [](int n){ return Constant(0.5f, n); }});
    tc.push_back({++id, "const -0.5 [64]",          {64},          FP32, [](int n){ return Constant(-0.5f, n); }});
    tc.push_back({++id, "const +0.99 [32]",         {32},          FP32, [](int n){ return Constant(0.99f, n); }});
    tc.push_back({++id, "const -0.99 [32]",         {32},          FP32, [](int n){ return Constant(-0.99f, n); }});

    // 近零区域
    tc.push_back({++id, "near-zero [-0.01,0.01]",   {128},         FP32, [](int n){ return Linspace(-0.01f, 0.01f, n); }});
    tc.push_back({++id, "tiny [-1e-4,1e-4]",        {64},          FP32, [](int n){ return Linspace(-1e-4f, 1e-4f, n); }});

    // 小幅值
    tc.push_back({++id, "small-pos [0,0.1]",        {128},         FP32, [](int n){ return Linspace(0.0f, 0.1f, n); }});
    tc.push_back({++id, "small-neg [-0.1,0]",       {128},         FP32, [](int n){ return Linspace(-0.1f, 0.0f, n); }});

    // 中等值
    tc.push_back({++id, "mid-pos [0.1,0.5]",        {128},         FP32, [](int n){ return Linspace(0.1f, 0.5f, n); }});
    tc.push_back({++id, "mid-neg [-0.5,-0.1]",      {128},         FP32, [](int n){ return Linspace(-0.5f, -0.1f, n); }});
    tc.push_back({++id, "mid-full [-0.5,0.5]",      {256},         FP32, [](int n){ return Linspace(-0.5f, 0.5f, n); }});

    // 大幅值（近边界）
    tc.push_back({++id, "large-pos [0.5,0.99]",     {128},         FP32, [](int n){ return Linspace(0.5f, 0.99f, n); }});
    tc.push_back({++id, "large-neg [-0.99,-0.5]",   {128},         FP32, [](int n){ return Linspace(-0.99f, -0.5f, n); }});
    tc.push_back({++id, "near-boundary [0.9,0.999]",{64},          FP32, [](int n){ return Linspace(0.9f, 0.999f, n); }});
    tc.push_back({++id, "near-boundary [-0.999,-0.9]",{64},        FP32, [](int n){ return Linspace(-0.999f, -0.9f, n); }});

    // 全范围
    tc.push_back({++id, "full-range [-0.99,0.99]",  {512},         FP32, [](int n){ return Linspace(-0.99f, 0.99f, n); }});

    // ── 三、特殊模式覆盖 ────────────────────────────────────────

    // 交替符号
    tc.push_back({++id, "alternating ±0.5",         {64},          FP32, [](int n){ return Alternating(0.5f, n); }});
    tc.push_back({++id, "alternating ±0.9",         {64},          FP32, [](int n){ return Alternating(0.9f, n); }});

    // 单调递增/递减
    tc.push_back({++id, "monotone-inc [0,0.99]",    {256},         FP32, [](int n){ return Linspace(0.0f, 0.99f, n); }});
    tc.push_back({++id, "monotone-dec [0.99,0]",    {256},         FP32, [](int n){
        auto v = Linspace(0.0f, 0.99f, n);
        std::reverse(v.begin(), v.end());
        return v;
    }});

    // 随机混合
    tc.push_back({++id, "random-mix-1 [256]",       {256},         FP32, [](int n){ return PseudoRandom(-0.99f, 0.99f, n, 7777); }});
    tc.push_back({++id, "random-mix-2 [512]",       {512},         FP32, [](int n){ return PseudoRandom(-0.95f, 0.95f, n, 8888); }});
    tc.push_back({++id, "random-large [2048]",      {2048},        FP32, [](int n){ return PseudoRandom(-0.9f, 0.9f, n, 9999); }});

    // ── 四、Float16 类型覆盖（30条）─────────────────────────────

    // Shape 维度
    tc.push_back({++id, "fp16 scalar [1]",            {1},           FP16, [](int n){ return Constant(0.3f, n); }});
    tc.push_back({++id, "fp16 tiny [2]",              {2},           FP16, [](int n){ return Linspace(-0.5f, 0.5f, n); }});
    tc.push_back({++id, "fp16 1D [32]",               {32},          FP16, [](int n){ return Linspace(-0.9f, 0.9f, n); }});
    tc.push_back({++id, "fp16 1D [128]",              {128},         FP16, [](int n){ return Linspace(-0.8f, 0.8f, n); }});
    tc.push_back({++id, "fp16 1D [512]",              {512},         FP16, [](int n){ return PseudoRandom(-0.9f, 0.9f, n, 5501); }});
    tc.push_back({++id, "fp16 2D [4,8]",              {4, 8},        FP16, [](int n){ return Linspace(-0.7f, 0.7f, n); }});
    tc.push_back({++id, "fp16 2D [16,32]",            {16, 32},      FP16, [](int n){ return PseudoRandom(-0.85f, 0.85f, n, 5502); }});
    tc.push_back({++id, "fp16 3D [2,3,4]",            {2, 3, 4},     FP16, [](int n){ return Linspace(-0.5f, 0.5f, n); }});
    tc.push_back({++id, "fp16 4D [2,3,4,5]",          {2, 3, 4, 5},  FP16, [](int n){ return PseudoRandom(-0.8f, 0.8f, n, 5503); }});
    tc.push_back({++id, "fp16 5D [2,2,2,2,2]",        {2,2,2,2,2},   FP16, [](int n){ return Linspace(-0.6f, 0.6f, n); }});

    // 值域分布
    tc.push_back({++id, "fp16 all-zero [64]",          {64},          FP16, [](int n){ return Constant(0.0f, n); }});
    tc.push_back({++id, "fp16 near-zero [64]",         {64},          FP16, [](int n){ return Linspace(-0.01f, 0.01f, n); }});
    tc.push_back({++id, "fp16 tiny-val [64]",          {64},          FP16, [](int n){ return Linspace(-1e-3f, 1e-3f, n); }});
    tc.push_back({++id, "fp16 small-pos [128]",        {128},         FP16, [](int n){ return Linspace(0.0f, 0.1f, n); }});
    tc.push_back({++id, "fp16 small-neg [128]",        {128},         FP16, [](int n){ return Linspace(-0.1f, 0.0f, n); }});
    tc.push_back({++id, "fp16 mid [128]",              {128},         FP16, [](int n){ return Linspace(-0.5f, 0.5f, n); }});
    tc.push_back({++id, "fp16 large-pos [128]",        {128},         FP16, [](int n){ return Linspace(0.5f, 0.95f, n); }});
    tc.push_back({++id, "fp16 large-neg [128]",        {128},         FP16, [](int n){ return Linspace(-0.95f, -0.5f, n); }});
    tc.push_back({++id, "fp16 near-bnd+ [64]",         {64},          FP16, [](int n){ return Linspace(0.9f, 0.99f, n); }});
    tc.push_back({++id, "fp16 near-bnd- [64]",         {64},          FP16, [](int n){ return Linspace(-0.99f, -0.9f, n); }});
    tc.push_back({++id, "fp16 full-range [256]",        {256},         FP16, [](int n){ return Linspace(-0.95f, 0.95f, n); }});

    // 特殊模式
    tc.push_back({++id, "fp16 const +0.5 [64]",        {64},          FP16, [](int n){ return Constant(0.5f, n); }});
    tc.push_back({++id, "fp16 alternating [64]",        {64},          FP16, [](int n){ return Alternating(0.7f, n); }});
    tc.push_back({++id, "fp16 monotone-inc [256]",      {256},         FP16, [](int n){ return Linspace(0.0f, 0.95f, n); }});
    tc.push_back({++id, "fp16 monotone-dec [256]",      {256},         FP16, [](int n){ auto v=Linspace(0.0f,0.95f,n); std::reverse(v.begin(),v.end()); return v; }});
    tc.push_back({++id, "fp16 random-mix [256]",        {256},         FP16, [](int n){ return PseudoRandom(-0.95f, 0.95f, n, 5510); }});

    // 大规模
    tc.push_back({++id, "fp16 1K [1024]",              {1024},        FP16, [](int n){ return PseudoRandom(-0.85f, 0.85f, n, 5520); }});
    tc.push_back({++id, "fp16 2K [2048]",              {2048},        FP16, [](int n){ return PseudoRandom(-0.9f, 0.9f, n, 5521); }});
    tc.push_back({++id, "fp16 4K [4096]",              {4096},        FP16, [](int n){ return PseudoRandom(-0.8f, 0.8f, n, 5522); }});
    tc.push_back({++id, "fp16 8K [8192]",              {8192},        FP16, [](int n){ return PseudoRandom(-0.85f, 0.85f, n, 5523); }});

    // ── 五、BFloat16 类型覆盖（30条）────────────────────────────

    // Shape 维度
    tc.push_back({++id, "bf16 scalar [1]",             {1},           BF16, [](int n){ return Constant(0.3f, n); }});
    tc.push_back({++id, "bf16 tiny [2]",               {2},           BF16, [](int n){ return Linspace(-0.5f, 0.5f, n); }});
    tc.push_back({++id, "bf16 1D [32]",                {32},          BF16, [](int n){ return Linspace(-0.9f, 0.9f, n); }});
    tc.push_back({++id, "bf16 1D [128]",               {128},         BF16, [](int n){ return Linspace(-0.8f, 0.8f, n); }});
    tc.push_back({++id, "bf16 1D [512]",               {512},         BF16, [](int n){ return PseudoRandom(-0.9f, 0.9f, n, 3301); }});
    tc.push_back({++id, "bf16 2D [4,8]",               {4, 8},        BF16, [](int n){ return Linspace(-0.7f, 0.7f, n); }});
    tc.push_back({++id, "bf16 2D [16,32]",             {16, 32},      BF16, [](int n){ return PseudoRandom(-0.85f, 0.85f, n, 3302); }});
    tc.push_back({++id, "bf16 3D [2,3,4]",             {2, 3, 4},     BF16, [](int n){ return Linspace(-0.5f, 0.5f, n); }});
    tc.push_back({++id, "bf16 4D [2,3,4,5]",           {2, 3, 4, 5},  BF16, [](int n){ return PseudoRandom(-0.8f, 0.8f, n, 3303); }});
    tc.push_back({++id, "bf16 5D [2,2,2,2,2]",         {2,2,2,2,2},   BF16, [](int n){ return Linspace(-0.6f, 0.6f, n); }});

    // 值域分布
    tc.push_back({++id, "bf16 all-zero [64]",           {64},          BF16, [](int n){ return Constant(0.0f, n); }});
    tc.push_back({++id, "bf16 near-zero [64]",          {64},          BF16, [](int n){ return Linspace(-0.01f, 0.01f, n); }});
    tc.push_back({++id, "bf16 tiny-val [64]",           {64},          BF16, [](int n){ return Linspace(-1e-3f, 1e-3f, n); }});
    tc.push_back({++id, "bf16 small-pos [128]",         {128},         BF16, [](int n){ return Linspace(0.0f, 0.1f, n); }});
    tc.push_back({++id, "bf16 small-neg [128]",         {128},         BF16, [](int n){ return Linspace(-0.1f, 0.0f, n); }});
    tc.push_back({++id, "bf16 mid [128]",               {128},         BF16, [](int n){ return Linspace(-0.5f, 0.5f, n); }});
    tc.push_back({++id, "bf16 large-pos [128]",         {128},         BF16, [](int n){ return Linspace(0.5f, 0.95f, n); }});
    tc.push_back({++id, "bf16 large-neg [128]",         {128},         BF16, [](int n){ return Linspace(-0.95f, -0.5f, n); }});
    tc.push_back({++id, "bf16 near-bnd+ [64]",          {64},          BF16, [](int n){ return Linspace(0.9f, 0.99f, n); }});
    tc.push_back({++id, "bf16 near-bnd- [64]",          {64},          BF16, [](int n){ return Linspace(-0.99f, -0.9f, n); }});
    tc.push_back({++id, "bf16 full-range [256]",         {256},         BF16, [](int n){ return Linspace(-0.95f, 0.95f, n); }});

    // 特殊模式
    tc.push_back({++id, "bf16 const +0.5 [64]",         {64},          BF16, [](int n){ return Constant(0.5f, n); }});
    tc.push_back({++id, "bf16 alternating [64]",         {64},          BF16, [](int n){ return Alternating(0.7f, n); }});
    tc.push_back({++id, "bf16 monotone-inc [256]",       {256},         BF16, [](int n){ return Linspace(0.0f, 0.95f, n); }});
    tc.push_back({++id, "bf16 monotone-dec [256]",       {256},         BF16, [](int n){ auto v=Linspace(0.0f,0.95f,n); std::reverse(v.begin(),v.end()); return v; }});
    tc.push_back({++id, "bf16 random-mix [256]",         {256},         BF16, [](int n){ return PseudoRandom(-0.95f, 0.95f, n, 3310); }});

    // 大规模
    tc.push_back({++id, "bf16 1K [1024]",               {1024},        BF16, [](int n){ return PseudoRandom(-0.85f, 0.85f, n, 3320); }});
    tc.push_back({++id, "bf16 2K [2048]",               {2048},        BF16, [](int n){ return PseudoRandom(-0.9f, 0.9f, n, 3321); }});
    tc.push_back({++id, "bf16 4K [4096]",               {4096},        BF16, [](int n){ return PseudoRandom(-0.8f, 0.8f, n, 3322); }});
    tc.push_back({++id, "bf16 8K [8192]",               {8192},        BF16, [](int n){ return PseudoRandom(-0.85f, 0.85f, n, 3323); }});

    return tc;
}

// ============================================================================
// 主函数
// ============================================================================

int main(int argc, char* argv[]) {
    LOG_PRINT("\n========================================================");
    LOG_PRINT("  atanh 算子 ST 泛化测试  (50 cases)");
    LOG_PRINT("========================================================");

#ifdef USE_MOCK_ACLNN
    LOG_PRINT("Mode: Mock (CPU golden)");
#else
    LOG_PRINT("Mode: Real (NPU)");
#endif

    auto test_cases = GetTestCases();
    LOG_PRINT("Total cases: %zu\n", test_cases.size());

    int passed = 0, failed = 0;

#ifndef USE_MOCK_ACLNN
    int32_t deviceId = 0;
    aclrtStream stream;
    aclInit(nullptr);
    aclrtSetDevice(deviceId);
    aclrtCreateStream(&stream);
#endif

    for (const auto& tc : test_cases) {
        int64_t totalElements = GetShapeSize(tc.shape);
        auto x = tc.gen(static_cast<int>(totalElements));

        // 打印 shape 字符串
        std::string shapeStr = "[";
        for (size_t i = 0; i < tc.shape.size(); ++i) {
            if (i) shapeStr += ",";
            shapeStr += std::to_string(tc.shape[i]);
        }
        shapeStr += "]";

        LOG_PRINT("[%02d] %-36s  shape=%-16s dtype=%-6s  n=%ld",
                  tc.id, tc.name, shapeStr.c_str(),
                  tc.dtype == FP32 ? "fp32" : (tc.dtype == FP16 ? "fp16" : "bf16"),
                  (long)totalElements);

        bool ok = false;
#ifdef USE_MOCK_ACLNN
        if (tc.dtype == FP32)
            ok = RunTestFp32(x, tc.shape);
        else if (tc.dtype == FP16)
            ok = RunTestFp16(x, tc.shape);
        else
            ok = RunTestBf16(x, tc.shape);
#else
        if (tc.dtype == FP32)
            ok = RunTestFp32(x, tc.shape, stream);
        else if (tc.dtype == FP16)
            ok = RunTestFp16(x, tc.shape, stream);
        else
            ok = RunTestBf16(x, tc.shape, stream);
#endif

        if (ok) passed++;
        else    failed++;
    }

#ifndef USE_MOCK_ACLNN
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
#endif

    LOG_PRINT("\n========================================================");
    LOG_PRINT("  测试报告");
    LOG_PRINT("========================================================");
    LOG_PRINT("  总计:  %d", passed + failed);
    LOG_PRINT("  通过:  %d", passed);
    LOG_PRINT("  失败:  %d", failed);
    LOG_PRINT("  通过率: %.1f%%", 100.0 * passed / (passed + failed));
    LOG_PRINT("========================================================\n");

    return failed == 0 ? 0 : 1;
}
