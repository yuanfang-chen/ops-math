#include <iostream>
#include <vector>
#include <cstdint>
#include <cmath>
#include <cstring>
#include "acl/acl.h"

// ---------- 小工具 ----------
#define CHECK_ACL(expr) do {                                     \
  aclError _ret = (expr);                                        \
  if (_ret != ACL_ERROR_NONE) {                                  \
    std::cerr << "ACL failed: " #expr " -> " << _ret << "\n";    \
    return 1;                                                    \
  }                                                              \
} while(0)

template <typename T>
static inline T floor_div_ref(T x, T y) {
    if constexpr (std::is_floating_point<T>::value) {
        return static_cast<T>(std::floor(static_cast<double>(x) / static_cast<double>(y)));
    } else if constexpr (std::is_unsigned<T>::value) {
        return (y == 0) ? static_cast<T>(0) : static_cast<T>(x / y);
    } else {
        if (y == 0) return static_cast<T>(0);
        T q = x / y; T r = x - q * y;
        if (r != 0) { bool rp = (r > 0), yp = (y > 0); if (rp != yp) --q; }
        return q;
    }
}

// ---------- 等形状 INT32（期望 AiCore） ----------
static int run_case_int32_equal_shape(aclrtStream stream) {
    const int64_t n = 64;
    std::vector<int32_t> hx(n), hy(n);
    for (int i = 0; i < n; ++i) {
        hx[i] = (i % 13) - 6;
        int t = (i % 9) - 4; hy[i] = (t == 0) ? 1 : t; // 避免除0
    }

    size_t bytes = n * sizeof(int32_t);
    void *dx=nullptr,*dy=nullptr,*do_=nullptr;
    CHECK_ACL(aclrtMalloc(&dx, bytes, ACL_MEM_MALLOC_NORMAL_ONLY));
    CHECK_ACL(aclrtMalloc(&dy, bytes, ACL_MEM_MALLOC_NORMAL_ONLY));
    CHECK_ACL(aclrtMalloc(&do_, bytes, ACL_MEM_MALLOC_NORMAL_ONLY));
    CHECK_ACL(aclrtMemcpy(dx, bytes, hx.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(dy, bytes, hy.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE));

    int64_t dims[1] = { n };
    aclTensorDesc* xDesc = aclCreateTensorDesc(ACL_INT32, 1, dims, ACL_FORMAT_ND);
    aclTensorDesc* yDesc = aclCreateTensorDesc(ACL_INT32, 1, dims, ACL_FORMAT_ND);
    aclTensorDesc* oDesc = aclCreateTensorDesc(ACL_INT32, 1, dims, ACL_FORMAT_ND);
    aclDataBuffer* xBuf = aclCreateDataBuffer(dx, bytes);
    aclDataBuffer* yBuf = aclCreateDataBuffer(dy, bytes);
    aclDataBuffer* oBuf = aclCreateDataBuffer(do_, bytes);

    const aclTensorDesc* inDesc[2] = { xDesc, yDesc };
    const aclDataBuffer* inBuf[2]  = { xBuf,  yBuf  };
    const aclTensorDesc* outDesc[1]= { oDesc };
    aclDataBuffer* outBuf[1]       = { oBuf  };
    aclopAttr* attr = aclopCreateAttr();

    CHECK_ACL(aclopCompileAndExecute(
        "FloorDiv",
        2, inDesc, inBuf,
        1, outDesc, outBuf,
        attr,
        ACL_ENGINE_SYS, ACL_COMPILE_SYS, /*opPath*/ nullptr,
        stream));
    CHECK_ACL(aclrtSynchronizeStream(stream));

    std::vector<int32_t> ho(n);
    CHECK_ACL(aclrtMemcpy(ho.data(), bytes, do_, bytes, ACL_MEMCPY_DEVICE_TO_HOST));

    bool ok = true;
    for (int i = 0; i < n; ++i) {
        int32_t ref = floor_div_ref<int32_t>(hx[i], hy[i]);
        if (ho[i] != ref) { std::cerr << "[Int32 EqualShape] @"
                    << i << ": got " << ho[i] << " expect " << ref << "\n"; ok=false; break; }
    }
    std::cout << (ok ? "[PASS] " : "[FAIL] ") << "Int32_EqualShape_AiCore\n";

    aclopDestroyAttr(attr);
    aclDestroyDataBuffer(xBuf); aclDestroyDataBuffer(yBuf); aclDestroyDataBuffer(oBuf);
    aclDestroyTensorDesc(xDesc); aclDestroyTensorDesc(yDesc); aclDestroyTensorDesc(oDesc);
    aclrtFree(dx); aclrtFree(dy); aclrtFree(do_);
    return ok ? 0 : 1;
}

// ---------- 等形状 FLOAT32（期望 AiCore） ----------
static int run_case_float32_equal_shape(aclrtStream stream) {
    const int64_t n = 32;
    std::vector<float> hx(n), hy(n);
    for (int i = 0; i < n; ++i) {
        hx[i] = float((i % 11) - 5) + 0.25f;
        float t = float((i % 7) - 3); hy[i] = (t == 0.f) ? 1.f : t;
    }

    size_t bytes = n * sizeof(float);
    void *dx=nullptr,*dy=nullptr,*do_=nullptr;
    CHECK_ACL(aclrtMalloc(&dx, bytes, ACL_MEM_MALLOC_NORMAL_ONLY));
    CHECK_ACL(aclrtMalloc(&dy, bytes, ACL_MEM_MALLOC_NORMAL_ONLY));
    CHECK_ACL(aclrtMalloc(&do_, bytes, ACL_MEM_MALLOC_NORMAL_ONLY));
    CHECK_ACL(aclrtMemcpy(dx, bytes, hx.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(dy, bytes, hy.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE));

    int64_t dims[1] = { n };
    aclTensorDesc* xDesc = aclCreateTensorDesc(ACL_FLOAT, 1, dims, ACL_FORMAT_ND);
    aclTensorDesc* yDesc = aclCreateTensorDesc(ACL_FLOAT, 1, dims, ACL_FORMAT_ND);
    aclTensorDesc* oDesc = aclCreateTensorDesc(ACL_FLOAT, 1, dims, ACL_FORMAT_ND);
    aclDataBuffer* xBuf = aclCreateDataBuffer(dx, bytes);
    aclDataBuffer* yBuf = aclCreateDataBuffer(dy, bytes);
    aclDataBuffer* oBuf = aclCreateDataBuffer(do_, bytes);

    const aclTensorDesc* inDesc[2] = { xDesc, yDesc };
    const aclDataBuffer* inBuf[2]  = { xBuf,  yBuf  };
    const aclTensorDesc* outDesc[1]= { oDesc };
    aclDataBuffer* outBuf[1]       = { oBuf  };
    aclopAttr* attr = aclopCreateAttr();

    CHECK_ACL(aclopCompileAndExecute(
        "FloorDiv",
        2, inDesc, inBuf,
        1, outDesc, outBuf,
        attr,
        ACL_ENGINE_SYS, ACL_COMPILE_SYS, nullptr,
        stream));
    CHECK_ACL(aclrtSynchronizeStream(stream));

    std::vector<float> ho(n);
    CHECK_ACL(aclrtMemcpy(ho.data(), bytes, do_, bytes, ACL_MEMCPY_DEVICE_TO_HOST));

    bool ok = true;
    for (int i = 0; i < n; ++i) {
        float ref = floor_div_ref<float>(hx[i], hy[i]);
        if (ho[i] != ref) { std::cerr << "[Float32 EqualShape] @"
                    << i << ": got " << ho[i] << " expect " << ref << "\n"; ok=false; break; }
    }
    std::cout << (ok ? "[PASS] " : "[FAIL] ") << "Float32_EqualShape_AiCore\n";

    aclopDestroyAttr(attr);
    aclDestroyDataBuffer(xBuf); aclDestroyDataBuffer(yBuf); aclDestroyDataBuffer(oBuf);
    aclDestroyTensorDesc(xDesc); aclDestroyTensorDesc(yDesc); aclDestroyTensorDesc(oDesc);
    aclrtFree(dx); aclrtFree(dy); aclrtFree(do_);
    return ok ? 0 : 1;
}

// ---------- 广播：x[N] / y[1]（通常回落 AICPU） ----------
static int run_case_int32_broadcast_scalar(aclrtStream stream) {
    const int64_t n = 20;
    std::vector<int32_t> hx(n); int32_t hy = -3;
    for (int i = 0; i < n; ++i) hx[i] = (i % 9) - 4;

    size_t bytesX = n * sizeof(int32_t), bytesY = sizeof(int32_t), bytesO = n * sizeof(int32_t);
    void *dx=nullptr,*dy=nullptr,*do_=nullptr;
    CHECK_ACL(aclrtMalloc(&dx, bytesX, ACL_MEM_MALLOC_NORMAL_ONLY));
    CHECK_ACL(aclrtMalloc(&dy, bytesY, ACL_MEM_MALLOC_NORMAL_ONLY));
    CHECK_ACL(aclrtMalloc(&do_, bytesO, ACL_MEM_MALLOC_NORMAL_ONLY));
    CHECK_ACL(aclrtMemcpy(dx, bytesX, hx.data(), bytesX, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(dy, bytesY, &hy,     bytesY, ACL_MEMCPY_HOST_TO_DEVICE));

    int64_t dimsX[1] = { n };
    int64_t dimsY[1] = { 1 };
    aclTensorDesc* xDesc = aclCreateTensorDesc(ACL_INT32, 1, dimsX, ACL_FORMAT_ND);
    aclTensorDesc* yDesc = aclCreateTensorDesc(ACL_INT32, 1, dimsY, ACL_FORMAT_ND);
    aclTensorDesc* oDesc = aclCreateTensorDesc(ACL_INT32, 1, dimsX, ACL_FORMAT_ND);
    aclDataBuffer* xBuf = aclCreateDataBuffer(dx, bytesX);
    aclDataBuffer* yBuf = aclCreateDataBuffer(dy, bytesY);
    aclDataBuffer* oBuf = aclCreateDataBuffer(do_, bytesO);

    const aclTensorDesc* inDesc[2] = { xDesc, yDesc };
    const aclDataBuffer* inBuf[2]  = { xBuf,  yBuf  };
    const aclTensorDesc* outDesc[1]= { oDesc };
    aclDataBuffer* outBuf[1]       = { oBuf  };
    aclopAttr* attr = aclopCreateAttr();

    CHECK_ACL(aclopCompileAndExecute(
        "FloorDiv",
        2, inDesc, inBuf,
        1, outDesc, outBuf,
        attr,
        ACL_ENGINE_SYS, ACL_COMPILE_SYS, nullptr,
        stream));
    CHECK_ACL(aclrtSynchronizeStream(stream));

    std::vector<int32_t> ho(n);
    CHECK_ACL(aclrtMemcpy(ho.data(), bytesO, do_, bytesO, ACL_MEMCPY_DEVICE_TO_HOST));

    bool ok = true;
    for (int i = 0; i < n; ++i) {
        int32_t ref = floor_div_ref<int32_t>(hx[i], hy);
        if (ho[i] != ref) { std::cerr << "[Int32 Broadcast Scalar] @"
                    << i << ": got " << ho[i] << " expect " << ref << "\n"; ok=false; break; }
    }
    std::cout << (ok ? "[PASS] " : "[FAIL] ") << "Int32_BroadcastScalar_AICPU\n";

    aclopDestroyAttr(attr);
    aclDestroyDataBuffer(xBuf); aclDestroyDataBuffer(yBuf); aclDestroyDataBuffer(oBuf);
    aclDestroyTensorDesc(xDesc); aclDestroyTensorDesc(yDesc); aclDestroyTensorDesc(oDesc);
    aclrtFree(dx); aclrtFree(dy); aclrtFree(do_);
    return ok ? 0 : 1;
}

// ---------- 主函数 ----------
int main() {
    // 0) 初始化 ACL 运行时（按需调整 deviceId）
    if (aclInit(nullptr) != ACL_ERROR_NONE) { std::cerr << "aclInit failed\n"; return 1; }
    int32_t deviceId = 0;
    if (aclrtSetDevice(deviceId) != ACL_ERROR_NONE) { std::cerr << "aclrtSetDevice failed\n"; return 1; }
    aclrtContext ctx=nullptr; aclrtStream stream=nullptr;
    if (aclrtCreateContext(&ctx, deviceId) != ACL_ERROR_NONE) { std::cerr << "createContext failed\n"; return 1; }
    if (aclrtCreateStream(&stream) != ACL_ERROR_NONE) { std::cerr << "createStream failed\n"; return 1; }

    // 1) 依次运行三个用例
    int rc = 0;
    rc |= run_case_int32_equal_shape(stream);     // 期望 AiCore
    rc |= run_case_float32_equal_shape(stream);   // 期望 AiCore
    rc |= run_case_int32_broadcast_scalar(stream);// 一般回落 AICPU

    // 2) 收尾
    aclrtDestroyStream(stream);
    aclrtDestroyContext(ctx);
    aclrtResetDevice(deviceId);
    aclFinalize();

    if (rc == 0) std::cout << "All FloorDiv graph examples PASS\n";
    else         std::cerr << "Some FloorDiv graph examples FAILED\n";
    return rc;
}

