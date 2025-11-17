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
    __aicore__ inline void CopyOut(uint32_t offset, uint32_t dataLength);
    __aicore__ inline void Compute(uint32_t offset, uint32_t dataLength);

private:
    TPipe pipe;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;

    GlobalTensor<T> outputGMY;

    int64_t tileNum_ = 0;
    uint32_t tileLength_ = 0;
    uint32_t lastTileLength_ = 0;
};

template <typename T>
__aicore__ inline void OnesLike<T>::Init(GM_ADDR x, GM_ADDR y, const OnesLikeTilingData* tilingData)
{
    if (GetBlockIdx() < tilingData->formerNum) {
        this->tileNum_ = tilingData->formerTileNum;
        this->tileLength_ = tilingData->formerTileLength;
        this->lastTileLength_ = tilingData->formerLastTileLength;

        outputGMY.SetGlobalBuffer((__gm__ T*)y + tilingData->formerLength * GetBlockIdx(), tilingData->formerLength);
    } else {
        this->tileNum_ = tilingData->tailTileNum;
        this->tileLength_ = tilingData->tailTileLength;
        this->lastTileLength_ = tilingData->tailLastTileLength;

        outputGMY.SetGlobalBuffer(
            (__gm__ T*)y + tilingData->formerLength * tilingData->formerNum +
                tilingData->tailLength * (GetBlockIdx() - tilingData->formerNum),
            tilingData->tailLength);
    }

    pipe.InitBuffer(outputQueueY, BUFFER_NUM, tileLength_ * sizeof(T));
}

template <typename T>
__aicore__ inline void OnesLike<T>::CopyOut(uint32_t offset, uint32_t dataLength)
{
    AscendC::LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    AscendC::DataCopy(outputGMY[offset], yLocal, dataLength);
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void OnesLike<T>::Compute(uint32_t offset, uint32_t dataLength)
{
    AscendC::LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();

    if constexpr (std::is_same_v<T, uint8_t> || std::is_same_v<T, int8_t> || std::is_same_v<T, bool>) {
        AscendC::Duplicate(yLocal.template ReinterpretCast<uint16_t>(), (uint16_t)0x0101, (dataLength + 1) / 2);
    } else if constexpr (std::is_same_v<T, float16_t>) {
        AscendC::Duplicate(yLocal, (T)1, dataLength);
    } else if constexpr (std::is_same_v<T, int32_t>) {
        AscendC::Duplicate(yLocal, (T)1, dataLength);
    } else if constexpr (std::is_same_v<T, float>) {
        AscendC::Duplicate(yLocal, (T)1, dataLength);
    } else if constexpr (std::is_same_v<T, bfloat16_t>) {
        AscendC::Duplicate(yLocal.template ReinterpretCast<uint16_t>(), (uint16_t)0x3F80, dataLength);
    }

    outputQueueY.EnQue<T>(yLocal);
}

template <typename T>
__aicore__ inline void OnesLike<T>::Process()
{
    uint32_t loopCount = tileNum_ * BUFFER_NUM;
    for (uint32_t i = 0; i < loopCount; i++) {
        Compute(i * tileLength_, tileLength_);
        CopyOut(i * tileLength_, tileLength_);
    }
    if (lastTileLength_ > 0) {
        Compute(loopCount * tileLength_, lastTileLength_);
        CopyOut(loopCount * tileLength_, lastTileLength_);
    }
}

} // namespace NsOnesLike
#endif // ones_like_H