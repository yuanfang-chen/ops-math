/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file reduce_sum_without_none.cpp
 * \brief kernel implementation for reduce_sum_without_none
 */

#include "arch32/reduce_sum_without_none.h"
#include "tiling_key_reduce_sum_without_none.h"

namespace ReduceSumWithoutNoneOp {

template <typename T>
__aicore__ inline void KernelReduceSumWithoutNone<T>::Init(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    // 解析 Tiling 数据
    GET_TILING_DATA(tilingData, tiling);
    
    A1_ = tilingData->a1Dim;
    R_ = tilingData->rDim;
    A0_ = tilingData->a0Dim;
    totalLength_ = tilingData->totalLength;
    rLengthAlign_ = tilingData->rLengthAlign;
    blockDim_ = tilingData->blockDim;
    rowsPerCore_ = tilingData->rowsPerCore;
    
    // 计算当前 Core 处理的行范围
    uint32_t blockIdx = GetBlockIdx();
    startRow_ = blockIdx * rowsPerCore_;
    endRow_ = std::min(startRow_ + rowsPerCore_, static_cast<uint32_t>(A1_));
    
    // 设置 GM 地址
    xGm_.SetGlobalBuffer((__gm__ T*)x, totalLength_);
    yGm_.SetGlobalBuffer((__gm__ T*)y, A1_);
    
    // 初始化 Pipe 和 Queue
    // AR 全载模式：每行 R 个元素，使用 double buffer
    pipe_.InitBuffer(inQueueX_, 2, rLengthAlign_ * sizeof(T));
    pipe_.InitBuffer(outQueueY_, 2, 32);  // 每行归约后为 1 个标量，32 字节对齐
    
    // 初始化临时 buffer
    // maskBuf: 用于 NaN 检测的 mask
    pipe_.InitBuffer(maskBuf_, rLengthAlign_ * sizeof(uint8_t));
    // xFilteredBuf: 用于存储过滤 NaN 后的数据
    pipe_.InitBuffer(xFilteredBuf_, rLengthAlign_ * sizeof(T));
    // reduceTmpBuf: ReduceSum 的临时 buffer
    uint32_t reduceTmpSize = (((rLengthAlign_ * sizeof(T) + 255) / 256) * 256 + 4095) / 4096 * 4096;
    pipe_.InitBuffer(reduceTmpBuf_, reduceTmpSize);
}

template <typename T>
__aicore__ inline void KernelReduceSumWithoutNone<T>::CopyIn_AR_FullLoad(uint32_t rowIdx)
{
    // 从 inQueueX 分配一个 tensor
    LocalTensor<T> xLocal = inQueueX_.AllocTensor<T>();
    
    // 从 GM 搬运数据到 UB
    // DataCopyPad 可以自动处理非对齐场景
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(R_ * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    DataCopyPad(xLocal, xGm_[rowIdx * R_], copyParams, padParams);
    
    // 入队
    inQueueX_.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void KernelReduceSumWithoutNone<T>::Compute_AR_FullLoad(uint32_t rowIdx)
{
    // 从 inQueueX 取出数据
    LocalTensor<T> xLocal = inQueueX_.DeQue<T>();
    
    // 获取临时 buffer
    LocalTensor<uint8_t> maskLocal = maskBuf_.Get<uint8_t>();
    LocalTensor<T> xFilteredLocal = xFilteredBuf_.Get<T>();
    LocalTensor<uint8_t> reduceTmpLocal = reduceTmpBuf_.Get<uint8_t>();
    
    // Step 1: NaN 过滤
    // 使用 Compare + Select 检测并替换 NaN
    NanFilter<T>(xFilteredLocal, xLocal, maskLocal, rLengthAlign_);
    
    // Step 2: 归约求和
    // 从 outQueueY 分配一个 tensor 用于存储结果
    LocalTensor<T> yLocal = outQueueY_.AllocTensor<T>();
    
    // 使用 ReduceSum Level 2 接口
    // 输入：rLengthAlign_ 个元素
    // 输出：1 个标量
    ReduceSum<T>(yLocal, xFilteredLocal, reduceTmpLocal, static_cast<int32_t>(rLengthAlign_));
    
    // 入队
    outQueueY_.EnQue<T>(yLocal);
    
    // 释放 xLocal
    inQueueX_.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void KernelReduceSumWithoutNone<T>::CopyOut_AR_FullLoad(uint32_t rowIdx)
{
    // 从 outQueueY 取出结果
    LocalTensor<T> yLocal = outQueueY_.DeQue<T>();
    
    // 从 UB 搬运数据到 GM
    DataCopyExtParams copyParams{1, 32, 0, 0, 0};  // 1 个标量，32 字节对齐
    DataCopyPad(yGm_[rowIdx], yLocal, copyParams);
    
    // 释放 yLocal
    outQueueY_.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void KernelReduceSumWithoutNone<T>::ProcessARFullLoad()
{
    // 逐行处理
    for (uint32_t row = startRow_; row < endRow_; row++) {
        CopyIn_AR_FullLoad(row);
        Compute_AR_FullLoad(row);
        CopyOut_AR_FullLoad(row);
    }
}

}  // namespace ReduceSumWithoutNoneOp

// Kernel 入口函数
extern "C" __global__ __aicore__ void reduce_sum_without_none(
    GM_ADDR x, GM_ADDR axes, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    
    // 获取模板参数（从 TilingKey 中解析）
    // Phase 1: 仅支持 AR 全载模式 + FP32
    using D_T_X = float;
    constexpr int32_t PATTERN = AR_PATTERN;
    constexpr int32_t IS_SPLIT = FULL_LOAD;
    
    // 实例化 Kernel 类
    ReduceSumWithoutNoneOp::KernelReduceSumWithoutNone<D_T_X> op;
    op.Init(x, y, tiling);
    
    // 编译时分支选择
    if constexpr (PATTERN == AR_PATTERN && IS_SPLIT == FULL_LOAD) {
        // AR 全载模式
        op.ProcessARFullLoad();
    }
    // 其他模式在 Phase 2 实现
}
