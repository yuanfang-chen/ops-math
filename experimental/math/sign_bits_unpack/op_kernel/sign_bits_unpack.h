/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2025 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 *
 * This program is free software: you can redistribute it and/or modify it.
 * Licensed under the CANN Open Software License Agreement Version 2.0 (the "License").
 * You may not use this file except in compliance with the License.
 * See the LICENSE file at the root of the repository for the full text of the License.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTIES OF ANY KIND, EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*!
 * \file sign_bits_unpack.h
 * \brief
*/
#ifndef SIGNBITSUNPACK_H
#define SIGNBITSUNPACK_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "sign_bits_unpack_tiling_data.h"
#include "sign_bits_unpack_tiling_key.h"

namespace NsSignBitsUnpack {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename T>
class SignBitsUnpack {
public:
    __aicore__ inline SignBitsUnpack(){};

    __aicore__ inline void Init(GM_ADDR input, GM_ADDR output, const SignBitsUnpackTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int32_t progress);
    __aicore__ inline void CopyOut(int32_t progress);
    __aicore__ inline void Compute(int32_t progress);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueue;
    GlobalTensor<uint8_t> inputGM;
    GlobalTensor<T> outputGM;

    uint32_t coreDataNum;
    uint32_t tileNum;
    uint32_t tileDataNum;
    uint32_t tailDataNum;
    uint32_t processDataNum;
};

template <typename T>
__aicore__ inline void SignBitsUnpack<T>::Init(GM_ADDR input, GM_ADDR output, const SignBitsUnpackTilingData* tilingData)
{
        ASSERT(AscendC::GetBlockNum() != 0 && "block dim can not be zero!");
        uint32_t coreNum = AscendC::GetBlockIdx();
        uint32_t globalBufferIndex = tilingData->bigCoreDataNum * AscendC::GetBlockIdx();
        this->tileDataNum = tilingData->tileDataNum;
        if (coreNum < tilingData->tailBlockNum) { 
          this->coreDataNum = tilingData->bigCoreDataNum;
          this->tileNum = tilingData->finalBigTileNum;
          this->tailDataNum = tilingData->bigTailDataNum;
        }
        else { 
          this->coreDataNum = tilingData->smallCoreDataNum;
          this->tileNum = tilingData->finalSmallTileNum;
          this->tailDataNum = tilingData->smallTailDataNum;
          globalBufferIndex -= (tilingData->bigCoreDataNum - tilingData->smallCoreDataNum) * (AscendC::GetBlockIdx() - tilingData->tailBlockNum);
        }
        inputGM.SetGlobalBuffer((__gm__ uint8_t*)input + globalBufferIndex, this->coreDataNum);
        outputGM.SetGlobalBuffer((__gm__ T*)output + globalBufferIndex * 8, this->coreDataNum * 8);
        pipe.InitBuffer(inputQueue, BUFFER_NUM, this->tileDataNum * sizeof(uint8_t));
        pipe.InitBuffer(outputQueue, BUFFER_NUM, this->tileDataNum * 8 * sizeof(T));
    }

template <typename T>
__aicore__ inline void SignBitsUnpack<T>::CopyIn(int32_t progress)
{
    AscendC::LocalTensor<uint8_t> inLocal = inputQueue.AllocTensor<uint8_t>();
    AscendC::DataCopy(inLocal, inputGM[progress * this->tileDataNum], this->processDataNum);
    inputQueue.EnQue(inLocal);
}

template <typename T>
__aicore__ inline void SignBitsUnpack<T>::CopyOut(int32_t progress)
{
    AscendC::LocalTensor<T> outLocal = outputQueue.DeQue<T>();
    AscendC::DataCopy(outputGM[progress * this->tileDataNum * 8], outLocal, this->processDataNum * 8);
    outputQueue.FreeTensor(outLocal);
}

template <typename T>
__aicore__ inline void SignBitsUnpack<T>::Compute(int32_t progress)
{
    AscendC::LocalTensor<uint8_t> inLocal = inputQueue.DeQue<uint8_t>();
    AscendC::LocalTensor<T> outLocal = outputQueue.AllocTensor<T>();
    
    outputQueue.EnQue<T>(outLocal);
    inputQueue.FreeTensor(inLocal);
}

template <typename T>
__aicore__ inline void SignBitsUnpack<T>::Process()
{
    int32_t loopCount = this->tileNum;
    this->processDataNum = this->tileDataNum;
    for (int32_t i = 0; i < loopCount; i++) {
        if (i == this->tileNum - 1) {
            this->processDataNum = this->tailDataNum;
        }
        CopyIn(i);
        Compute(i);
        CopyOut(i);
    }
}

} // namespace NsSignBitsUnpack
#endif // SignBitsUnpack_H
