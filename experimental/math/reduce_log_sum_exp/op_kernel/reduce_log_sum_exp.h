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
 * \file reduce_log_sum_exp.h
 * \brief
*/


#ifndef REDUCE_LOG_SUM_EXP_H
#define REDUCE_LOG_SUM_EXP_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "reduce_log_sum_exp_tiling_data.h"
#include "reduce_log_sum_exp_tiling_key.h"

namespace MyReduceLogSumExp{

using namespace AscendC;
using namespace std;

constexpr int32_t BUFFER_NUM = 2;

template <typename TYPE_X, typename TYPE_Y>
class KernelReduceLogSumExp {
public:
    __aicore__ inline KernelReduceLogSumExp(){};

    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR y, ReduceLogSumExpTilingData& tiling);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int32_t progress);
    __aicore__ inline void CopyOut(int32_t progress);
    __aicore__ inline void Compute(int32_t progress);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueY;

    TBuf<QuePosition::VECCALC> tmpFloat;
    TBuf<QuePosition::VECCALC> tmp1Buf;
    TBuf<QuePosition::VECCALC> maskBuf;
    TBuf<QuePosition::VECCALC> workBuf;
    TBuf<QuePosition::VECCALC> sumBuf;

    GlobalTensor<TYPE_X> xGm;
    GlobalTensor<TYPE_X> yGm;
    uint32_t cycleDataNum;
    uint32_t cycleNum;
    
    uint32_t coreDataNum;
    uint32_t tailCoreNum;
    
    uint32_t tileDataNum;
    uint32_t tileNum;
    uint32_t tailDataNum;
    
    vector<int32_t> axes;
    vector<int32_t> shapeNum;
    vector<int32_t> strides;
    vector<bool> reduceMask;

    uint32_t inputNum;
    uint32_t processDataNum;
    uint32_t globalBufferIndex;
};

template <typename TYPE_X, typename TYPE_Y>
__aicore__ inline void KernelReduceLogSumExp<TYPE_X, TYPE_Y>::Init(GM_ADDR x, GM_ADDR y, ReduceLogSumExpTilingData& tiling)
{
    ASSERT(GetBlockNum() != 0 && "block dim can not be zero!");
    uint32_t coreId = GetBlockIdx();
    globalBufferIndex = (tiling.coreDataNum + 1) * coreId;
    if (coreId < tiling.tailCoreNum) {
        this->coreDataNum = tiling.coreDataNum + 1;
    } else {
        this->coreDataNum = tiling.coreDataNum;
        globalBufferIndex -= (coreId - tailCoreNum);
    }
    this->tileDataNum = tiling.tileDataNum;
    this->tileNum = tiling.tileNum;
    this->tailDataNum = tiling.tailDataNum;
    this->cycleDataNum = tiling.cycleDataNum;
    this->cycleNum = tiling.cycleNum;
    this->axes = tiling.axes;
    this->shapeNum = tiling.shapeNum;
    this->strides = tiling.strides;
    this->inputNum = tiling.inputNum;

    reduceMask.resize(shapeNum.size(), false);
    for (uint32_t i = 1; i <= axes[0]; i++) {
        reduceMask[axes[i]] = true;
    }
    xGm.SetGlobalBuffer((__gm__ TYPE_X*)x, this->inputNum);
    yGm.SetGlobalBuffer((__gm__ TYPE_Y*)y + globalBufferIndex, this->coreDataNum);
    pipe.InitBuffer(inQueueX, BUFFER_NUM, this->tileDataNum * sizeof(TYPE_X));
    pipe.InitBuffer(outQueueY, BUFFER_NUM, this->tileDataNum * sizeof(TYPE_Y));
    
    pipe.InitBuffer(tmp1Buf, this->tileDataNum * sizeof(TYPE_X));
    pipe.InitBuffer(tmpFloat, this->tileDataNum * sizeof(float));
    pipe.InitBuffer(sumBuf, this->tileDataNum * sizeof(float));
    pipe.InitBuffer(maskBuf, this->tileDataNum * sizeof(TYPE_X));
    pipe.InitBuffer(workBuf, this->tileDataNum * sizeof(float));
}

template <typename TYPE_X, typename TYPE_Y>
__aicore__ inline void KernelReduceLogSumExp<TYPE_X, TYPE_Y>::CopyIn(int32_t Offset)
{
    LocalTensor<TYPE_X> xLocal = inQueueX.AllocTensor<TYPE_X>();
    uint32_t blockLen = sizeof(TYPE_X);
    uint32_t srcStride = (strides[axes[axes[0]]] - 1) * (uint32_t)sizeof(TYPE_X);
    DataCopyExtParams copyParams {(uint16_t)processDataNum, blockLen, srcStride, 0, 0};
    DataCopyPadExtParams<TYPE_X> padParams {false, 0, 0, 0};
    DataCopyPad(xLocal, xGm[Offset], copyParams, padParams);
    inQueueX.EnQue(xLocal);
}

template <typename TYPE_X, typename TYPE_Y>
__aicore__ inline void KernelReduceLogSumExp<TYPE_X, TYPE_Y>::CopyOut(int32_t Offset)
{
    LocalTensor<TYPE_Y> yLocal = outQueueY.DeQue<TYPE_Y>();
    DataCopyExtParams copyParams {(uint16_t)1, sizeof(TYPE_Y), 0, 0, 0};
    DataCopyPadExtParams<TYPE_X> padParams {false, 0, 0, 0};
    DataCopyPad(yGm[Offset], yLocal, copyParams, padParams);
    outQueueY.FreeTensor(yLocal);
}

template <typename TYPE_X, typename TYPE_Y>
__aicore__ inline void KernelReduceLogSumExp<TYPE_X, TYPE_Y>::Compute()
{
    LocalTensor<TYPE_X> indices = inQueueX.DeQue<TYPE_X>();
    LocalTensor<TYPE_X> outputIndices = outQueueY.AllocTensor<TYPE_X>();
    LocalTensor<float> work = workBuf.Get<float>();
    LocalTensor<float> sum = sumBuf.Get<float>();
    LocalTensor<TYPE_X> tmp =tmp1Buf.Get<TYPE_X>();
    LocalTensor<float> tmpFloat =tmpFloatBuf.Get<float>();
    uint32_t rsvdCnt = 0;
    if constexpr (std::is_same_v<TYPE_X, half>) {
        LocalTensor<uint16_t> mask = maskBuf.Get<uint16_t>();
        Duplicate<uint16_t>(mask, 0x8000u, 128);
        GatherMaskParams parms = {1, (uint16_t)processDataNum, 8, 0};
        GatherMask(tmp, indices, mask, false, 0, parms, rsvdCnt);
        Cast(tmpFloat, tmp, RoundMode::CAST_NONE, processDataNum);
        Exp(sum, tmpFloat, processDataNum);
        ReduceSum(sum, sum, work, processDataNum);
        Ln(sum, sum, 1);
        Cast(outputIndices, sum, RoundMode::CAST_ROUND, 1);
    }
    else {
        LocalTensor<uint32_t> mask = maskBuf.Get<uint32_t>();
        Duplicate<uint32_t>(mask, 0x80808080u, 64);
        GatherMaskParams parms = {1, (uint16_t)processDataNum, 8, 0};
        GatherMask(tmp, indices, mask, false, 0, {1, (uint16_t)processDataNum, 8, 0}, rsvdCnt);
        Exp(sum, tmp, processDataNum);
        ReduceSum(sum, sum, work, processDataNum);
        Ln(sum, sum, 1);
        Adds(outputIndices, sum, 0, 1);
    }
    inQueueX.FreeTensor(indices);
    outQueueY.EnQue(outputIndices);
}

template <typename TYPE_X, typename TYPE_Y>
__aicore__ inline void KernelReduceLogSumExp<TYPE_X, TYPE_Y>::Process()
{
    for (int k = 0; k < coreDataNum; k++) {

        for (int i = 0; i < cycleNum; i++) {
            vector<uint32_t> shapeIdx;
            uint32_t Offset = 0;
            uint32_t tmp = k * ;
            for (int j = shapeNum[0]; j > 0; j--) {
                if (reduceMask[j]) {
                    continue;
                }
                shapeIdx[j] = tmp % shapeNum[j];
                tmp /= shapeNum[j];
            }
            tmp = i * cycleDataNum;
            for (int j = shapeNum[0]; j > 0; j--) {
                if (reduceMask[j]) {
                    shapeIdx[j] = tmp % shapeNum[j];
                    tmp /= shapeNum[j];
                }
            }
            for (int j = shapeNum[0]; j > 0; j--) {
                Offset += shapeIdx[j] * strides[j];
            }
            this->processDataNum = this->tileDataNum;
            for (int32_t j = 0; j < this->tileNum - 1; j++) {
                CopyIn(Offset);
                Compute();
                CopyOut(Offset);
                Offset += this->tileDataNum;
            }
            this->processDataNum = this->tailDataNum;
            CopyIn(Offset);
            Compute();
            CopyOut(Offset);
        }
    }
}

} // namespace MyReduceLogSumExp

#endif // REDUCE_LOG_SUM_EXP_H