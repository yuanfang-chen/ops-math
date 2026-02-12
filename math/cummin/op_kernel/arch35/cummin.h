/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file cummin_regbase.h
 * \brief cummin
 */

#ifndef CUMMIN_REGBASE_H
#define CUMMIN_REGBASE_H

#include "cummin_regbase_common.h"
namespace Modulate {
using namespace AscendC;

// tiling 切 L
template<typename T>
class Cummin : public ModulateBaseKernel<T>
{
public:
    __aicore__ inline Cummin(TPipe &tpipe);
    __aicore__ inline void Init(const CumminRegbaseTilingData &tilingData, GM_ADDR x, GM_ADDR y, GM_ADDR indices);
    __aicore__ inline void Process();
protected:
    __aicore__ inline void InitParams();
    __aicore__ inline void SetGmAddr(GM_ADDR x, GM_ADDR scale, GM_ADDR shift, GM_ADDR y);

private:
    CumminNData data_;
    Tpipe pipe_;
    int64_t blockIdx_;
    int64_t cacheLine_;
    int64_t allocLength_;
    GlobalTensor<T> xGm_;
    GlobalTensor<T> yGm_;
    GlobalTensor<T> indicelsGm_;

    TQue<TPosition::VECIN, BUFFER_NUM> selectXQue_;
    TQue<TPosition::VECIN, BUFFER_NUM> selectIndicesQue_;
    TQue<TPosition::VECIN, BUFFER_NUM> yQue_;
    TQue<TPosition::VECIN, BUFFER_NUM> indicesQue_;

    LocalTensor<T> selectXDataLocal_;
    LocalTensor<int64_t> selectIndicesDataLocal;
    LocalTensor<T> yDataLocal;
    LocalTensor<int64_t> pindicesDataLocal;
};

template<typename T>
__aicore__ inline void Cummin<T>::Init(const CumminRegbaseTilingData &tilingData, GM_ADDR x, GM_ADDR y)
{
    blockIdx_ = GetBlockIdx();
    R = tilingData.R;
    data_ = tilingData.data;
    int64_t baseOffset = blockIdx_ * tilingData.MRows * tilingData.R * tilingData.N;
    cacheLine_ = data_.ubLines - 1;
    xGm_.SetGlobalBuffer((__gm__ T*)x + baseOffset);
    yGm_.SetGlobalBuffer((__gm__ T*)y + baseOffset);
    indicelsGm_.SetGlobalBuffer((__gm__ T*)indices + baseOffset);
    allocLength_ = data_.allocLength;

    pipe.InitBuffer(selectXQue_, BUFFER_NUM, allocLength_ * sizeof(T));
    pipe.InitBuffer(selectIndicesQue_, BUFFER_NUM, allocLength_ * sizeof(int64_t));

    pipe.InitBuffer(yQue_, BUFFER_NUM, cacheLine_ * allocLength_ * sizeof(T));
    pipe.InitBuffer(indicesQue_, BUFFER_NUM, cacheLine_ * allocLength_ * sizeof(int64_t));

}

template<typename T>
__aicore__ inline void Cummin<T>::Process()
{
    for(int i = 0 i<data_.s)
}

// tiling 切 D
template<typename T>
class ModulateD : public ModulateBaseKernel<T>
{
public:
    __aicore__ inline ModulateD(TPipe &tpipe, const CumminRegbaseTilingData &tilingData) :
                                ModulateBaseKernel<T>(tpipe, tilingData){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR scale, GM_ADDR shift, GM_ADDR y);
    __aicore__ inline void Process();
protected:
    __aicore__ inline void InitParams();
    __aicore__ inline void SetGmAddr(GM_ADDR x, GM_ADDR scale, GM_ADDR shift, GM_ADDR y);
private:
    uint64_t currentD_;
};

template<typename T>
__aicore__ inline void ModulateD<T>::Init(GM_ADDR x, GM_ADDR scale, GM_ADDR shift, GM_ADDR y)
{
    InitParams();
    this->InitBuffers();
    SetGmAddr(x, scale, shift, y);
}

template<typename T>
__aicore__ inline void ModulateD<T>::InitParams()
{
    // 初始化基本参数
    this->InitBaseParams();

    // 区分大小核
    if (this->blockIdx_ < this->formerCoreNum_) {
        this->dataNum_ = this->formerDataNum_;
        currentD_ = this->blockIdx_ * this->formerDataNum_;
    } else {
        this->dataNum_ = this->tailDataNum_;
        currentD_ = this->formerCoreNum_ * this->formerDataNum_ +
                          (this->blockIdx_ - this->formerCoreNum_) * this->tailDataNum_;
    }
    this->batchStartId_ = 0;
    this->batchEndId_ = this->inputB_;
    this->maxCalcNum_ = this->dataNum_ < this->maxCalcNum_ ? this->dataNum_ : this->maxCalcNum_;
}

template<typename T>
__aicore__ inline void ModulateD<T>::SetGmAddr(GM_ADDR x, GM_ADDR scale, GM_ADDR shift, GM_ADDR y)
{
    this->xGm_.SetGlobalBuffer((__gm__ T*)x + currentD_);
    this->yGm_.SetGlobalBuffer((__gm__ T*)y + currentD_);
    this->scaleGm_.SetGlobalBuffer((__gm__ T*)scale + currentD_);
    this->shiftGm_.SetGlobalBuffer((__gm__ T*)shift + currentD_);
}

template<typename T>
__aicore__ inline void ModulateD<T>::Process()
{
    for (uint64_t BId = 0; BId < this->inputB_; BId++) {
        // 处理D方向
        uint64_t numD = 0;
        for (uint64_t DId = 0; DId < this->dataNum_; DId += numD) {
            numD = (DId + this->maxCalcNum_ > this->dataNum_) ? (this->dataNum_ - DId) : this->maxCalcNum_;
            uint64_t scaleOffset = BId * this->inputD_ + DId;
            this->CopyInScaleShift(numD, scaleOffset);
            // 处理L方向
            for (uint64_t LId = 0; LId < this->inputL_; LId++) {
                uint64_t xOffset = BId * this->inputL_ * this->inputD_ + LId * this->inputD_ + DId;
                this->CopyInX(1, numD, xOffset);
                this->Compute(1, numD);
                this->CopyOutY(1, numD, xOffset);
            }
            this->FreeScaleShift();
        }
    }
}
}
#endif // CUMMIN_REGBASE_H