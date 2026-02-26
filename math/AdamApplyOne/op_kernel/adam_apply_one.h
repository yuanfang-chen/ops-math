/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ADAM_APPLY_ONE_H
#define ADAM_APPLY_ONE_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"

namespace NsAdamApplyOne {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename T>
class AdamApplyOne {
public:
    __aicore__ inline AdamApplyOne(){};

    __aicore__ inline void Init(GM_ADDR m, GM_ADDR v, GM_ADDR grad, 
                                GM_ADDR mOut, GM_ADDR vOut,
                                const AdamApplyOneTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueM;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueV;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueGrad;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueM;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueV;

    GlobalTensor<T> inputGMM;
    GlobalTensor<T> inputGMV;
    GlobalTensor<T> inputGMGrad;
    GlobalTensor<T> outputGMM;
    GlobalTensor<T> outputGMV;

    TBuf<TPosition::VECCALC> tmpBufGrad2;
    TBuf<TPosition::VECCALC> tmpBufM;
    TBuf<TPosition::VECCALC> tmpBufV;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
    float beta1_ = 0.9f;
    float beta2_ = 0.999f;
    float oneMinusBeta1_ = 0.1f;
    float oneMinusBeta2_ = 0.001f;
};

template <typename T>
__aicore__ inline void AdamApplyOne<T>::Init(GM_ADDR m, GM_ADDR v, GM_ADDR grad,
                                             GM_ADDR mOut, GM_ADDR vOut,
                                             const AdamApplyOneTilingData* tilingData)
{
    int64_t blockIdx = AscendC::GetBlockIdx();
    int64_t offset = tilingData->totalNum / AscendC::GetBlockIdx();
    (void)offset;
    int64_t remainderLength = tilingData->totalNum - tilingData->blockFactor * blockIdx;
    blockLength_ = (remainderLength > tilingData->blockFactor) ? tilingData->blockFactor : remainderLength;
    ubLength_ = tilingData->ubFactor;
    beta1_ = tilingData->beta1;
    beta2_ = tilingData->beta2;
    oneMinusBeta1_ = tilingData->oneMinusBeta1;
    oneMinusBeta2_ = tilingData->oneMinusBeta2;

    inputGMM.SetGlobalBuffer((__gm__ T*)m + tilingData->blockFactor * blockIdx, blockLength_);
    inputGMV.SetGlobalBuffer((__gm__ T*)v + tilingData->blockFactor * blockIdx, blockLength_);
    inputGMGrad.SetGlobalBuffer((__gm__ T*)grad + tilingData->blockFactor * blockIdx, blockLength_);
    outputGMM.SetGlobalBuffer((__gm__ T*)mOut + tilingData->blockFactor * blockIdx, blockLength_);
    outputGMV.SetGlobalBuffer((__gm__ T*)vOut + tilingData->blockFactor * blockIdx, blockLength_);

    pipe.InitBuffer(inputQueueM, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(inputQueueV, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(inputQueueGrad, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueM, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueV, BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(tmpBufGrad2, ubLength_ * sizeof(T));
    pipe.InitBuffer(tmpBufM, ubLength_ * sizeof(T));
    pipe.InitBuffer(tmpBufV, ubLength_ * sizeof(T));
}

template <typename T>
__aicore__ inline void AdamApplyOne<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    AscendC::LocalTensor<T> mLocal = inputQueueM.AllocTensor<T>();
    AscendC::LocalTensor<T> vLocal = inputQueueV.AllocTensor<T>();
    AscendC::LocalTensor<T> gradLocal = inputQueueGrad.AllocTensor<T>();
    
    AscendC::DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = currentNum * sizeof(T);
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    
    AscendC::DataCopyPad(mLocal, inputGMM[progress * ubLength_], copyParams, {false, 0, 0, 0});
    AscendC::DataCopyPad(vLocal, inputGMV[progress * ubLength_], copyParams, {false, 0, 0, 0});
    AscendC::DataCopyPad(gradLocal, inputGMGrad[progress * ubLength_], copyParams, {false, 0, 0, 0});
    
    inputQueueM.EnQue(mLocal);
    inputQueueV.EnQue(vLocal);
    inputQueueGrad.EnQue(gradLocal);
}

template <typename T>
__aicore__ inline void AdamApplyOne<T>::Compute(int64_t currentNum)
{
    AscendC::LocalTensor<T> mLocal = inputQueueM.DeQue<T>();
    AscendC::LocalTensor<T> vLocal = inputQueueV.DeQue<T>();
    AscendC::LocalTensor<T> gradLocal = inputQueueGrad.DeQue<T>();
    AscendC::LocalTensor<T> mOutLocal = outputQueueM.AllocTensor<T>();
    AscendC::LocalTensor<T> vOutLocal = outputQueueV.AllocTensor<T>();
    
    AscendC::LocalTensor<T> grad2Local = tmpBufGrad2.Get<T>();
    AscendC::LocalTensor<T> tmpMLocal = tmpBufM.Get<T>();
    AscendC::LocalTensor<T> tmpVLocal = tmpBufV.Get<T>();
    
    AscendC::Mul(grad2Local, gradLocal, gradLocal, currentNum);
    
    AscendC::Muls(mOutLocal, mLocal, beta1_, currentNum);
    AscendC::Muls(tmpMLocal, gradLocal, oneMinusBeta1_, currentNum);
    AscendC::Add(mOutLocal, mOutLocal, tmpMLocal, currentNum);
    
    AscendC::Muls(vOutLocal, vLocal, beta2_, currentNum);
    AscendC::Muls(tmpVLocal, grad2Local, oneMinusBeta2_, currentNum);
    AscendC::Add(vOutLocal, vOutLocal, tmpVLocal, currentNum);
    
    outputQueueM.EnQue<T>(mOutLocal);
    outputQueueV.EnQue<T>(vOutLocal);
    inputQueueM.FreeTensor(mLocal);
    inputQueueV.FreeTensor(vLocal);
    inputQueueGrad.FreeTensor(gradLocal);
}

template <typename T>
__aicore__ inline void AdamApplyOne<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    AscendC::LocalTensor<T> mOutLocal = outputQueueM.DeQue<T>();
    AscendC::LocalTensor<T> vOutLocal = outputQueueV.DeQue<T>();
    
    AscendC::DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = currentNum * sizeof(T);
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    
    AscendC::DataCopyPad(outputGMM[progress * ubLength_], mOutLocal, copyParams);
    AscendC::DataCopyPad(outputGMV[progress * ubLength_], vOutLocal, copyParams);
    
    outputQueueM.FreeTensor(mOutLocal);
    outputQueueV.FreeTensor(vOutLocal);
}

template <typename T>
__aicore__ inline void AdamApplyOne<T>::Process()
{
    int64_t loopCount = (blockLength_ + ubLength_ - 1) / ubLength_;
    for (int64_t i = 0; i < loopCount; i++) {
        int64_t currentNum = (i == (loopCount - 1)) ? (blockLength_ - ubLength_ * i) : ubLength_;
        CopyIn(i, currentNum);
        Compute(currentNum);
        CopyOut(i, currentNum);
    }
}

}

#endif
