/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of the
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * You may not use the file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file my_apply_adam_w.h
 * \brief MyApplyAdamW Kernel performance optimization version
 */
#ifndef MY_APPLY_ADAM_W_PERFORMANCE_OPTIMIZED_H
#define MY_APPLY_ADAM_W_PERFORMANCE_OPTIMIZED_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "arch35/my_apply_adam_w_struct.h"
#include <type_traits>

using namespace AscendC;
using namespace Ops::Base;

namespace MyApplyAdamWKernel {

// TilingKey 枚举定义
enum class MyApplyAdamWTilingKey : uint32_t {
    TILING_KEY_SMALL_F16 = 0,
    TILING_KEY_SMALL_F32 = 1, 
    TILING_KEY_SMALL_B16 = 2,
    TILING_KEY_MEDIUM_F16 = 3,
    TILING_KEY_MEDIUM_F32 = 4,
    TILING_KEY_MEDIUM_B16 = 5,
    TILING_KEY_LARGE_F16 = 6,
    TILING_KEY_LARGE_F32 = 7,
    TILING_KEY_LARGE_B16 = 8,
};

// 优化版数据类型转换宏 - 用于提升性能
#define PERF_CAST_TO_FP32(dst, src, len) \
    if constexpr (std::is_same_v<T, half>) { \
        Cast(dst, src, RoundMode::CAST_NONE, (len)); \
    } else if constexpr (std::is_same_v<T, bfloat16_t>) { \
        Cast(dst, src, RoundMode::CAST_NONE, (len)); \
    } else { /* T is float */ \
        DataCopy(dst, src, (len) * sizeof(T)); \
    }

#define PERF_CAST_FROM_FP32(dst, src, len) \
    if constexpr (std::is_same_v<T, half>) { \
        Cast(dst, src, RoundMode::CAST_ROUND, (len)); \
    } else if constexpr (std::is_same_v<T, bfloat16_t>) { \
        Cast(dst, src, RoundMode::CAST_ROUND, (len)); \
    } else { /* T is float */ \
        DataCopy(dst, src, (len) * sizeof(T)); \
    }

// 性能优化 - 更详细的Tiling数据结构
struct MyApplyAdamWTilingData {
    int64_t totalNum;        // 总元素数
    int64_t blockFactor;     // 每个核处理的元素数
    int64_t ubFactor;        // 每次UB处理的元素数
    int64_t dataType;        // 数据类型标识 (0=fp16, 1=fp32, 2=bf16)
    float lr;                // 学习率
    float beta1;             // 一阶矩衰减率
    float beta2;             // 二阶矩衰减率
    float epsilon;           // 数值稳定性常数
    float weightDecay;       // 权重衰减系数
    int64_t tilingKey;       // 当前tiling选择
};

// 性能增强缓冲区大小设置
constexpr int64_t UB_SIZE = 128 * 1024;  // 128KB
constexpr int64_t DOUBLE_BUFFER_NUM = 2;   // 双缓冲
constexpr int64_t PERF_OPTIMIZED_PIPE_BARRIER = 1;  // 性能优化标志

template <typename T>
class MyApplyAdamWKernel {
public:
    __aicore__ inline MyApplyAdamWKernel() {}

    __aicore__ inline void Init(GM_ADDR var, GM_ADDR m, GM_ADDR v, GM_ADDR grad,
                                 GM_ADDR workspace, GM_ADDR tiling);
    __aicore__ inline void Process();

private:
    __aicore__ inline void PerfOptimizedCopyIn(int64_t offset, int64_t length);
    __aicore__ inline void ProcessCalculatePerfEnhanced(
        const LocalTensor<T> &varIn,
        const LocalTensor<T> &mIn,
        const LocalTensor<T> &vIn,
        const LocalTensor<T> &gradIn,
        LocalTensor<T> &varOut,
        LocalTensor<T> &mOut,
        LocalTensor<T> &vOut,
        int64_t length);
    __aicore__ inline void PerfOptimizedCopyOut(int64_t offset, int64_t length);

private:
    TPipe pipe;

    // 性能增强双缓冲队列设置
    TQue<QuePosition::VECIN, DOUBLE_BUFFER_NUM> varInQueue;
    TQue<QuePosition::VECIN, DOUBLE_BUFFER_NUM> mInQueue;
    TQue<QuePosition::VECIN, DOUBLE_BUFFER_NUM> vInQueue;
    TQue<QuePosition::VECIN, DOUBLE_BUFFER_NUM> gradInQueue;

    // 性能增强输出队列
    TQue<QuePosition::VECOUT, DOUBLE_BUFFER_NUM> varOutQueue;
    TQue<QuePosition::VECOUT, DOUBLE_BUFFER_NUM> mOutQueue;
    TQue<QuePosition::VECOUT, DOUBLE_BUFFER_NUM> vOutQueue;

    // 额外高性能计算临时缓冲区 - 用于内存对齐和访问优化
    TBuf<QuePosition::VECCALC> varFp32Tmp;
    TBuf<QuePosition::VECCALC> mFp32Tmp;
    TBuf<QuePosition::VECCALC> vFp32Tmp;
    TBuf<QuePosition::VECCALC> gradFp32Tmp;
    TBuf<QuePosition::VECCALC> mOutFp32Tmp;
    TBuf<QuePosition::VECCALC> vOutFp32Tmp;
    TBuf<QuePosition::VECCALC> varOutFp32Tmp;

    // 高性能优化临时缓冲区
    TBuf<QuePosition::VECCALC> highPerfTmpBuf1;
    TBuf<QuePosition::VECCALC> highPerfTmpBuf2;
    TBuf<QuePosition::VECCALC> highPerfTmpBuf3;
    TBuf<QuePosition::VECCALC> perfOptimizedGradSqFp32Buf;
    TBuf<QuePosition::VECCALC> perfOptimizedVSqrtFp32Buf;
    TBuf<QuePosition::VECCALC> streamingBuffer;

    // 内存对齐优化变量
    GlobalTensor<T> varGm;
    GlobalTensor<T> mGm;
    GlobalTensor<T> vGm;
    GlobalTensor<T> gradGm;

    // 性能增强参数
    int64_t blockIdx = 0;
    int64_t totalNum = 0;
    int64_t blockFactor = 0;
    int64_t ubFactor = 0;
    int64_t blockOffset = 0;
    int64_t numPerCore = 0;
    int64_t tailNum = 0;

    float lr = 0.001f;
    float beta1 = 0.9f;
    float beta2 = 0.999f;
    float epsilon = 1e-8f;
    float weightDecay = 0.01f;
    int64_t tilingKey = 0;    // 当前tiling选择标记

    // 性能监控参数
    int64_t processedBlocks = 0;
    int64_t currentLoopIterations = 0;
};

} // namespace MyApplyAdamWKernel

#endif // MY_APPLY_ADAM_W_PERFORMANCE_OPTIMIZED_H