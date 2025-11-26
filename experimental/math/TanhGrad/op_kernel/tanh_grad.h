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
 * \file tanh_grad.h
 * \brief
 */
#ifndef TANH_GRAD_H
#define TANH_GRAD_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "tanh_grad_tiling_data.h"
#include "tanh_grad_tiling_key.h"

namespace MyTanhGrad {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename TYPE_Y, typename TYPE_DY, typename TYPE_DX>
class KernelTanhGrad {
public:
    __aicore__ inline KernelTanhGrad(){};

    __aicore__ inline void Init(
        GM_ADDR y, GM_ADDR dy, GM_ADDR dx, uint64_t smallCoreDataNum, uint64_t bigCoreDataNum, uint64_t finalBigTileNum,
        uint64_t finalSmallTileNum, uint64_t tileDataNum, uint64_t smallTailDataNum, uint64_t bigTailDataNum,
        uint64_t tailBlockNum);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int32_t progress);
    __aicore__ inline void CopyOut(int32_t progress);
    __aicore__ inline void Compute(int32_t progress);

private:
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> inQueueY;
    AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> inQueueDY;
    AscendC::TQue<AscendC::QuePosition::VECOUT, BUFFER_NUM> outQueueDX;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> tmp1;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> tmp2;
    AscendC::GlobalTensor<TYPE_Y> yGm;
    AscendC::GlobalTensor<TYPE_DY> dyGm;
    AscendC::GlobalTensor<TYPE_DX> dxGm;
    uint64_t coreDataNum;
    uint64_t tileNum;
    uint64_t tileDataNum;
    uint64_t tailDataNum;
    uint64_t processDataNum;
};

template <typename TYPE_Y, typename TYPE_DY, typename TYPE_DX>
__aicore__ inline void KernelTanhGrad<TYPE_Y, TYPE_DY, TYPE_DX>::Init(
    GM_ADDR y, GM_ADDR dy, GM_ADDR dx, uint64_t smallCoreDataNum, uint64_t bigCoreDataNum, uint64_t finalBigTileNum,
    uint64_t finalSmallTileNum, uint64_t tileDataNum, uint64_t smallTailDataNum, uint64_t bigTailDataNum,
    uint64_t tailBlockNum)
{
    ASSERT(AscendC::GetBlockNum() != 0 && "block dim can not be zero!");
    uint64_t coreId = AscendC::GetBlockIdx();
    uint64_t globalBufferIndex = bigCoreDataNum * coreId;
    this->tileDataNum = tileDataNum;
    if (coreId < tailBlockNum) {
        this->coreDataNum = bigCoreDataNum;
        this->tileNum = finalBigTileNum;
        this->tailDataNum = bigTailDataNum;
    } else {
        this->coreDataNum = smallCoreDataNum;
        this->tileNum = finalSmallTileNum;
        this->tailDataNum = smallTailDataNum;
        globalBufferIndex -= (bigCoreDataNum - smallCoreDataNum) * (coreId - tailBlockNum);
    }
    yGm.SetGlobalBuffer((__gm__ TYPE_Y*)y + globalBufferIndex, this->coreDataNum);
    dyGm.SetGlobalBuffer((__gm__ TYPE_DY*)dy + globalBufferIndex, this->coreDataNum);
    dxGm.SetGlobalBuffer((__gm__ TYPE_DX*)dx + globalBufferIndex, this->coreDataNum);
    pipe.InitBuffer(inQueueY, BUFFER_NUM, this->tileDataNum * sizeof(TYPE_Y));
    pipe.InitBuffer(inQueueDY, BUFFER_NUM, this->tileDataNum * sizeof(TYPE_DY));
    pipe.InitBuffer(outQueueDX, BUFFER_NUM, this->tileDataNum * sizeof(TYPE_DX));
    
    // 为中间计算分配临时缓冲区
    if constexpr (!std::is_same_v<TYPE_Y, float32_t> || !std::is_same_v<TYPE_DY, float32_t>) {
        pipe.InitBuffer(tmp1, this->tileDataNum * sizeof(float));
        pipe.InitBuffer(tmp2, this->tileDataNum * sizeof(float));
    }
}

template <typename TYPE_Y, typename TYPE_DY, typename TYPE_DX>
__aicore__ inline void KernelTanhGrad<TYPE_Y, TYPE_DY, TYPE_DX>::CopyIn(int32_t progress)
{
    AscendC::LocalTensor<TYPE_Y> yLocal = inQueueY.AllocTensor<TYPE_Y>();
    AscendC::LocalTensor<TYPE_DY> dyLocal = inQueueDY.AllocTensor<TYPE_DY>();
    
    AscendC::DataCopy(yLocal, yGm[progress * this->tileDataNum], this->processDataNum);
    AscendC::DataCopy(dyLocal, dyGm[progress * this->tileDataNum], this->processDataNum);
    
    inQueueY.EnQue(yLocal);
    inQueueDY.EnQue(dyLocal);
}

template <typename TYPE_Y, typename TYPE_DY, typename TYPE_DX>
__aicore__ inline void KernelTanhGrad<TYPE_Y, TYPE_DY, TYPE_DX>::CopyOut(int32_t progress)
{
    AscendC::LocalTensor<TYPE_DX> dxLocal = outQueueDX.DeQue<TYPE_DX>();
    AscendC::DataCopy(dxGm[progress * this->tileDataNum], dxLocal, this->processDataNum);
    outQueueDX.FreeTensor(dxLocal);
}

template <typename TYPE_Y, typename TYPE_DY, typename TYPE_DX>
__aicore__ inline void KernelTanhGrad<TYPE_Y, TYPE_DY, TYPE_DX>::Compute(int32_t progress)
{
    AscendC::LocalTensor<TYPE_Y> yLocal = inQueueY.DeQue<TYPE_Y>();
    AscendC::LocalTensor<TYPE_DY> dyLocal = inQueueDY.DeQue<TYPE_DY>();
    AscendC::LocalTensor<TYPE_DX> dxLocal = outQueueDX.AllocTensor<TYPE_DX>();

    if constexpr (std::is_same_v<TYPE_Y, float32_t> && std::is_same_v<TYPE_DY, float32_t> && std::is_same_v<TYPE_DX, float32_t>) {
        // 全为float类型时的优化计算路径
        // dx = dy * (1 - y²)
        AscendC::Muls(dxLocal, yLocal, -1.0f, this->processDataNum);  // -y
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(dxLocal, dxLocal, yLocal, this->processDataNum); // -y²
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(dxLocal, dxLocal, 1.0f, this->processDataNum);  // 1 - y²
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(dxLocal, dxLocal, dyLocal, this->processDataNum); // dy * (1 - y²)
    } else {
        // 处理混合精度或非float类型
        AscendC::LocalTensor<float> yFloat = tmp1.Get<float>();
        AscendC::LocalTensor<float> dyFloat = tmp2.Get<float>();
        
        // 转换为float进行计算
        AscendC::Cast(yFloat, yLocal, AscendC::RoundMode::CAST_NONE, this->processDataNum);
        AscendC::Cast(dyFloat, dyLocal, AscendC::RoundMode::CAST_NONE, this->processDataNum);
        AscendC::PipeBarrier<PIPE_V>();
        
        // 计算 tanh_grad: dx = dy * (1 - y²)
        AscendC::Muls(yFloat, yFloat, -1.0f, this->processDataNum);  // -y
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(yFloat, yFloat, yFloat, this->processDataNum);  // -y² (注意：这里yFloat存储的是中间结果)
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(yFloat, yFloat, 1.0f, this->processDataNum);   // 1 - y²
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(yFloat, yFloat, dyFloat, this->processDataNum); // dy * (1 - y²)
        AscendC::PipeBarrier<PIPE_V>();
        
        // 转换回目标类型
        AscendC::Cast(dxLocal, yFloat, AscendC::RoundMode::CAST_NONE, this->processDataNum);
    }

    outQueueDX.EnQue<TYPE_DX>(dxLocal);
    inQueueY.FreeTensor(yLocal);
    inQueueDY.FreeTensor(dyLocal);
}

template <typename TYPE_Y, typename TYPE_DY, typename TYPE_DX>
__aicore__ inline void KernelTanhGrad<TYPE_Y, TYPE_DY, TYPE_DX>::Process()
{
    int32_t loopCount = this->tileNum;
    this->processDataNum = this->tileDataNum;
    for (int32_t i = 0; i < loopCount - 1; i++) {
        CopyIn(i);
        Compute(i);
        CopyOut(i);
    }
    this->processDataNum = this->tailDataNum;
    CopyIn(loopCount - 1);
    Compute(loopCount - 1);
    CopyOut(loopCount - 1);
}

} // namespace MyTanhGrad
#endif // TANH_GRAD_H