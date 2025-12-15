/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2025 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Shi Xiangyang <@shi-xiangyang225>
 * - Su Tonghua <@sutonghua>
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
 * \file split.h
 * \brief
 */
#ifndef __SPLIT_H__
#define __SPLIT_H__

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "split_tiling_data.h"
#include "split_tiling_key.h"
#include "split_utils.h"

namespace NsSplit {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename T>
class Split {
public:
    __aicore__ inline Split(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, SplitTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int32_t progress);
    __aicore__ inline void CopyWorkIn(uint32_t calCount,  uint32_t WorkOffIndex);
    __aicore__ inline void CopyOut(uint32_t calCount);
    __aicore__ inline void Compute(int32_t progress);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueue;
    TBuf<QuePosition::VECCALC> Tmp;
    GlobalTensor<T> xGm;
    GlobalTensor<T> yGm;
    GlobalTensor<T> workGm;

    uint32_t coreDataNum;
    uint32_t tileNum;
    uint32_t tileDataNum;
    uint32_t tailDataNum;
    uint32_t processDataNum;

    uint32_t globalBufferIndex;

    uint32_t indices_or_sections[10];
    uint32_t splitLen[11];
    int64_t axis;
    bool isEven;
    uint32_t shape[8];
    uint32_t srcdim;
    uint32_t totalNums;
    uint32_t unit;
    uint32_t indices_len;
    GM_ADDR ybase;
};

template <typename T>
__aicore__ inline void Split<T>::Init(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, SplitTilingData* tilingData)
{
    ASSERT(AscendC::GetBlockNum() != 0 && "block dim can not be zero!");
    uint32_t coreIdx = GetBlockIdx();
    this-> globalBufferIndex = tilingData->bigCoreDataNum * coreIdx;
    this->tileDataNum = tilingData->tileDataNum;
    this->srcdim = tilingData->srcdim;
    this->totalNums = tilingData->totalNums;
    this->unit = tilingData->unit;
    this->indices_len = tilingData->indices_len;
    this->ybase = y;//标记tensorlist起始地址
    this->axis = tilingData->axis;//-1默认展成一维切分
    this->isEven = tilingData->isEven;
    for (int i = 0; i < 10; ++i) {
        this->indices_or_sections[i] = tilingData->indices_or_sections[i];
        this->splitLen[i] = tilingData->splitLen[i];
    }
    this->splitLen[10] = tilingData->splitLen[10];
    for (int i = 0; i < 8; ++i) {
        this->shape[i] = tilingData->shape[i];
    }
    if (coreIdx < tilingData->tailBlockNum) {
        this->coreDataNum = tilingData->bigCoreDataNum;//（单位：元素数）
        this->tileNum = tilingData->finalBigTileNum;
        this->tailDataNum = tilingData->bigTailDataNum;
    } else {
        this->coreDataNum = tilingData->smallCoreDataNum;
        this->tileNum = tilingData->finalSmallTileNum;
        this->tailDataNum = tilingData->smallTailDataNum;
        globalBufferIndex -= (tilingData->bigCoreDataNum - tilingData->smallCoreDataNum) * (coreIdx - tilingData->tailBlockNum);
    }
    xGm.SetGlobalBuffer((__gm__ T*)x + globalBufferIndex, this->coreDataNum);
    workGm.SetGlobalBuffer((__gm__ T*)workspace, this->totalNums);
    // 分配本地缓冲区（双缓冲）
    pipe.InitBuffer(inQueue, BUFFER_NUM, this->tileDataNum * sizeof(T));
    pipe.InitBuffer(outQueue, BUFFER_NUM, this->tileDataNum * sizeof(T));
    pipe.InitBuffer(Tmp, 4 * sizeof(T));
}

template <typename T>
__aicore__ inline void Split<T>::CopyIn(int32_t progress)
{
    LocalTensor<T> xLocal = inQueue.AllocTensor<T>();
    DataCopy(xLocal, xGm[progress * this->tileDataNum], this->processDataNum);
    inQueue.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void Split<T>::CopyWorkIn(uint32_t calCount,  uint32_t WorkOffIndex)
{
    LocalTensor<T> yLocal = outQueue.AllocTensor<T>();
    DataCopyPadInAdaptive(yLocal, workGm[WorkOffIndex], calCount);
    outQueue.EnQue(yLocal);
}

template <typename T>
__aicore__ inline void Split<T>::CopyOut(uint32_t calCount)
{
    LocalTensor<T> yLocal = outQueue.DeQue<T>();  
    DumpTensor(yLocal, 0, calCount);
    DataCopyPadOutAdaptive(yGm, yLocal, calCount);
    outQueue.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Split<T>::Compute(int32_t progress)
{
    LocalTensor<T> xLocal = inQueue.DeQue<T>();
    if(axis < 0){
        AscendC::DataCopy(workGm[progress * this->tileDataNum], xLocal ,this->processDataNum);
    }
    else{
        if(isEven){
            uint32_t section = static_cast<uint32_t>(indices_or_sections[0]);
            for (uint32_t i = 0; i < this->processDataNum; ++i) {
                uint32_t globalIdx = globalBufferIndex + progress * this->tileDataNum + i;
                uint32_t outputOffset = CalIndex(this->shape, this->srcdim, this->totalNums, this->axis, section, globalIdx, this->unit);
                T origalValue = xLocal.GetValue(i);
                workGm.SetValue(outputOffset,origalValue);
            }
        }else{
            for (uint32_t i = 0; i < this->processDataNum; ++i) {
                uint32_t globalIdx = globalBufferIndex + progress * this->tileDataNum + i;
                uint32_t outputOffset = CalIndex(this->shape, this->srcdim , this->totalNums, this->axis,this->indices_or_sections, indices_len,globalIdx, this->unit);
                T origalValue = xLocal.GetValue(i);
                workGm.SetValue(outputOffset,origalValue);
            }
        }
    }
    inQueue.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void Split<T>::Process()
{
    uint32_t loopCount = this->tileNum;
    this->processDataNum = this->tileDataNum;
    for (uint32_t i = 0; i < loopCount - 1; i++) {
        CopyIn(i);
        Compute(i);
    }
    this->processDataNum = this->tailDataNum;
    CopyIn(loopCount - 1);
    Compute(loopCount - 1);

    SyncAll();
    Barrier();
    
    if(AscendC::GetBlockIdx() == 0){
        //将数据从workgm搬入ygm
        int64_t WorkOffIndex = 0;
        if(this->isEven){
            for(int32_t i = 0; i < this->indices_or_sections[0] ; i++){
                yGm.SetGlobalBuffer(GetTensorAddr<T>(i,this->ybase), this->splitLen[0]);
                CopyWorkIn(this->splitLen[0],WorkOffIndex);
                CopyOut(this->splitLen[0]);
                WorkOffIndex += this->splitLen[0];
            }
        }else{
            for(int32_t i = 0; i < this->indices_len + 1 ; i++){
                yGm.SetGlobalBuffer(GetTensorAddr<T>(i,this->ybase), this->splitLen[i]);
                CopyWorkIn(this->splitLen[i], WorkOffIndex);
                CopyOut(this->splitLen[i]);
                WorkOffIndex += this->splitLen[i];
            }
        }
    }
}

} // namespace NsSplit
#endif // SPLIT_H