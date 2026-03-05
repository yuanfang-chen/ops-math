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
 * \file reduce_sum_without_none.h
 * \brief kernel implementation for reduce_sum_without_none
 */

#ifndef REDUCE_SUM_WITHOUT_NONE_H
#define REDUCE_SUM_WITHOUT_NONE_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "../reduce_sum_without_none_tiling_data.h"  // 使用标准 C++ TilingData 定义
#include "nan_filter.h"

namespace ReduceSumWithoutNoneOp {

using namespace AscendC;

// 归约模式
constexpr int32_t AR_PATTERN = 0;      // AR 模式（最后一维归约）
constexpr int32_t ARA_PATTERN = 1;     // ARA 模式（非最后一维归约）

// 载入模式
constexpr int32_t FULL_LOAD = 0;       // 全载模式
constexpr int32_t SPLIT_LOAD = 1;      // 分载模式

template <typename T>
class KernelReduceSumWithoutNone {
public:
    __aicore__ inline KernelReduceSumWithoutNone() {}
    __aicore__ inline ~KernelReduceSumWithoutNone() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR tiling);
    
    // AR 全载模式
    __aicore__ inline void ProcessARFullLoad();

private:
    // AR 全载模式内部方法
    __aicore__ inline void CopyIn_AR_FullLoad(uint32_t rowIdx);
    __aicore__ inline void Compute_AR_FullLoad(uint32_t rowIdx);
    __aicore__ inline void CopyOut_AR_FullLoad(uint32_t rowIdx);

private:
    // GM 地址
    GlobalTensor<T> xGm_;
    GlobalTensor<T> yGm_;
    
    // Tiling 数据
    uint64_t A1_;
    uint64_t R_;
    uint64_t A0_;
    uint64_t totalLength_;
    uint64_t rLengthAlign_;
    uint32_t blockDim_;
    uint32_t rowsPerCore_;
    
    // 计算范围
    uint32_t startRow_;
    uint32_t endRow_;
    
    // Pipe 和 Queue
    TPipe pipe_;
    TQue<QuePosition::VECIN, 2> inQueueX_;
    TQue<QuePosition::VECOUT, 2> outQueueY_;
    
    // 临时 buffer
    TBuf<QuePosition::VECCALC> maskBuf_;
    TBuf<QuePosition::VECCALC> xFilteredBuf_;
    TBuf<QuePosition::VECCALC> reduceTmpBuf_;
};

}  // namespace ReduceSumWithoutNoneOp

#endif  // REDUCE_SUM_WITHOUT_NONE_H
