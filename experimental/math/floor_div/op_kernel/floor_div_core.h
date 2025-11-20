/**
 * FloorDiv core math, shared by AiCore and optional AICPU.
 */
#pragma once
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace FloorDivCore {

template <typename T>
struct is_integer_type
    : std::integral_constant<bool,
                             std::is_integral<T>::value &&
                             !std::is_same<T, bool>::value> {};

// 新增：哪些类型按“浮点”逻辑走
template <typename T>
struct is_float_like : std::false_type {};

template <>
struct is_float_like<float> : std::true_type {};

template <>
struct is_float_like<half> : std::true_type {};

template <>
struct is_float_like<bfloat16_t> : std::true_type {};


// 有符号整数：floor 除法（TensorFlow 风格）
template <typename T>
__attribute__((always_inline)) inline T FloorDivScalarIntImpl(T x, T y)
{
    // C/C++ 除法向 0 截断
    T q = x / y;
    T r = x - q * y;
    if (r != 0) {
        bool rPos = (r > 0);
        bool yPos = (y > 0);
        if (rPos != yPos) {
            q -= static_cast<T>(1);
        }
    }
    return q;
}

// 无符号整数：正常除法，防止 y==0 崩溃
template <typename T>
__attribute__((always_inline)) inline T FloorDivScalarUnsignedImpl(T x, T y)
{
    if (y == 0) {
        return static_cast<T>(0);
    }
    return static_cast<T>(x / y);
}

// 统一的标量计算入口
template <typename T>
__attribute__((always_inline)) inline T FloorDivScalar(T x, T y)
{
    // 1. 浮点族（float / half / bfloat16）：全部提升到 float32 计算
    if constexpr (is_float_like<T>::value) {
        float xf = static_cast<float>(x);
        float yf = static_cast<float>(y);
        float qf = std::floor(xf / yf);      // 用 float32 做 floor
        return static_cast<T>(qf);           // 再 cast 回原类型（half / bf16 / float）
    }
    // 2. 无符号整数（uint8 / uint16 / uint32 / uint64 等）
    else if constexpr (std::is_unsigned<T>::value && is_integer_type<T>::value) {
        return FloorDivScalarUnsignedImpl<T>(x, y);
    }
    // 3. 有符号整数（int8 / int16 / int32 / int64）
    else if constexpr (is_integer_type<T>::value) {
        return FloorDivScalarIntImpl<T>(x, y);
    }
    // 4. 其他类型，保底：返回 0（理论上不会走到）
    else {
        return static_cast<T>(0);
    }
}


template <typename T>
inline void FloorDivArray(const T* __restrict x,
                          const T* __restrict y,
                          T* __restrict out,
                          uint32_t n)
{
    for (uint32_t i = 0; i < n; ++i) {
        out[i] = FloorDivScalar<T>(x[i], y[i]);
    }
}

} // namespace FloorDivCore