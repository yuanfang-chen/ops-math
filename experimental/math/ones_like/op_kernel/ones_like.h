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
 * \file ones_like.h
 * \brief
 */
#ifndef ones_like_H
#define ones_like_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "ones_like_tiling_data.h"
#include "ones_like_tiling_key.h"

namespace NsOnesLike {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename T>
class OnesLike {
public:
    __aicore__ inline OnesLike(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const OnesLikeTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyOut(int32_t progress);
    __aicore__ inline void Compute(const int32_t dataLength);

private:
    TPipe pipe;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;
    int64_t tileNum_ = 0;
    uint32_t tileLength_ = 0;
};

template <typename T>
__aicore__ inline void OnesLike<T>::Init(GM_ADDR x, GM_ADDR y, const OnesLikeTilingData* tilingData)
{
    blockLength_ = tilingData->totalLength / AscendC::GetBlockNum();
    tileNum_ = tilingData->tileNum;
    tileLength_ = blockLength_ / tileNum_ / BUFFER_NUM;

    outputGMY.SetGlobalBuffer((__gm__ T*)y + blockLength_ * AscendC::GetBlockIdx(), blockLength_);

    pipe.InitBuffer(outputQueueY, BUFFER_NUM, tileLength_ * sizeof(T));
}

template <typename T>
__aicore__ inline void OnesLike<T>::CopyOut(int32_t progress)
{
    AscendC::LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    AscendC::DataCopy(outputGMY[progress * tileLength_], yLocal, tileLength_);
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void OnesLike<T>::Compute(int32_t progress)
{
    AscendC::LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();

    if constexpr (std::is_same_v<T, uint8_t> || std::is_same_v<T, int8_t> || std::is_same_v<T, bool>) {
        AscendC::Duplicate(yLocal.template Reinterpret<uint16_t>(), 0x0101, (tileLength_ + 1) / 2);
    } else if constexpr (std::is_same_v<T, float16_t>) {
        AscendC::Duplicate(yLocal, (T)1, tileLength_);
    } else if constexpr (std::is_same_v<T, int32_t>) {
        AscendC::Duplicate(yLocal, (T)1, tileLength_);
    } else if constexpr (std::is_same_v<T, float>) {
        AscendC::Duplicate(yLocal, (T)1, tileLength_);
    } else if constexpr (std::is_same_v<T, bfloat16_t>) {
        AscendC::Duplicate(yLocal.template Reinterpret<uint16_t>(), 0x3F80, tileLength_);
    }

    outputQueueY.EnQue<T>(yLocal);
}

template <typename T>
__aicore__ inline void OnesLike<T>::Process()
{
    int32_t loopCount = tileNum_ * BUFFER_NUM;
    for (int32_t i = 0; i < loopCount; i++) {
        Compute(i);
        CopyOut(i);
    }
}

} // namespace NsOnesLike
#endif // ones_like_H