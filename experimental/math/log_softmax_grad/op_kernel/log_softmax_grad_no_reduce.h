/**
 * This program is free software, you can redistribute it and/or modify it.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file log_softmax_grad_no_reduce.h
 * \brief
 */
#ifndef __LOG_SOFTMAX_GRAD_NO_REDUCE_H__
#define __LOG_SOFTMAX_GRAD_NO_REDUCE_H__

#include "log_softmax_grad_base.h"

namespace NsLogSoftmaxGrad {

template <typename T>
class LogSoftmaxGradNoReduce : public LogSoftmaxGradBase<T> {
public:
    __aicore__ inline LogSoftmaxGradNoReduce() = default;

    __aicore__ inline void Init(LogSoftmaxGradTilingData& tiling, TPipe* pipePtr) {
        this->BaseInit(tiling);
        auto singleBufSize = this->ubMaxElems_ * sizeof(float);
        pipePtr->InitBuffer(inQueDy_, DOUBLE_BUF, singleBufSize);
        pipePtr->InitBuffer(inQueX_, DOUBLE_BUF, singleBufSize);
        pipePtr->InitBuffer(outQueZ_, DOUBLE_BUF, singleBufSize);
    }

    __aicore__ inline void Process(GM_ADDR x, GM_ADDR y, GM_ADDR z) {
    }

private:
    __aicore__ inline void CopyInDy() {
    }

    __aicore__ inline void CopyInX() {
    }

    __aicore__ inline void CopyOut() {
    }

    __aicore__ inline void Compute() {
    }

private:
    TQue<QuePosition::VECIN, DOUBLE_BUF> inQueDy_;
    TQue<QuePosition::VECIN, DOUBLE_BUF> inQueX_;
    TQue<QuePosition::VECOUT, DOUBLE_BUF> outQueZ_;
};

}  // namespace NsLogSoftmaxGrad
#endif  // __LOG_SOFTMAX_GRAD_NO_REDUCE_H__