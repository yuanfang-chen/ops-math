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
//#ifndef SQRT_H
//#define SQRT_H
#ifndef TANHGRAD_H
#define TANHGRAD_H
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "tanh_grad_tiling_data.h"
#include "tanh_grad_tiling_key.h"

namespace MyTanhGrad {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename TYPE_X, typename TYPE_Y>
class KernelTanhGrad {
public:
    __aicore__ inline KernelTanhGrad(){};

    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR dx, GM_ADDR y, uint64_t smallCoreDataNum, uint64_t bigCoreDataNum, uint64_t finalBigTileNum,
        uint64_t finalSmallTileNum, uint64_t tileDataNum, uint64_t smallTailDataNum, uint64_t bigTailDataNum,
        uint64_t tailBlockNuma);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int32_t progress);
    __aicore__ inline void CopyOut(int32_t progress);
    __aicore__ inline void Compute(int32_t progress);

private:
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> inQueueX;
    AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> inQueueDX;
    AscendC::TQue<AscendC::QuePosition::VECOUT, BUFFER_NUM> outQueueY;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> tmp1;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> tmp2;
    AscendC::GlobalTensor<TYPE_X> xGm;
    AscendC::GlobalTensor<TYPE_X> dxGm;
    AscendC::GlobalTensor<TYPE_Y> yGm;
    uint64_t coreDataNum;
    uint64_t tileNum;
    uint64_t tileDataNum;
    uint64_t tailDataNum;
    uint64_t processDataNum;
};

template <typename TYPE_X, typename TYPE_Y>
__aicore__ inline void KernelTanhGrad<TYPE_X, TYPE_Y>::Init(
    GM_ADDR x, GM_ADDR dx, GM_ADDR y, uint64_t smallCoreDataNum, uint64_t bigCoreDataNum, uint64_t finalBigTileNum,
    uint64_t finalSmallTileNum, uint64_t tileDataNum, uint64_t smallTailDataNum, uint64_t bigTailDataNum,
    uint64_t tailBlockNum)
{   
        // 调试信息
    AscendC::printf("SqrtGrad Kernel Init with 2 inputs\n");
    //
    AscendC::printf("INIT information2\n");
    ASSERT(AscendC::GetBlockNum() != 0 && "block dim can not be zero!");
    uint64_t coreId = AscendC::GetBlockIdx();
    uint64_t globalBufferIndex = bigCoreDataNum * coreId;
    this->tileDataNum = tileDataNum;
    //
    AscendC::printf("INIT information3\n");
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
    xGm.SetGlobalBuffer((__gm__ TYPE_X*)x + globalBufferIndex, this->coreDataNum);
    dxGm.SetGlobalBuffer((__gm__ TYPE_X*)dx + globalBufferIndex, this->coreDataNum);
    yGm.SetGlobalBuffer((__gm__ TYPE_Y*)y + globalBufferIndex, this->coreDataNum);
    pipe.InitBuffer(inQueueX, BUFFER_NUM, this->tileDataNum * sizeof(TYPE_X));
    pipe.InitBuffer(inQueueDX, BUFFER_NUM, this->tileDataNum * sizeof(TYPE_X));
    pipe.InitBuffer(outQueueY, BUFFER_NUM, this->tileDataNum * sizeof(TYPE_Y));
    if constexpr (!std::is_same_v<TYPE_X, float32_t>) {
      pipe.InitBuffer(tmp1, this->tileDataNum * sizeof(float));
      pipe.InitBuffer(tmp2, this->tileDataNum * sizeof(float)); //增加输入变量dx的类型转换需要缓冲区
     
    }
    //
     printf("bigCoreDataNum=%lu, finalBigTileNum=%lu， bigTailDataNum=%lu, smallCoreDataNum=%lu, finalSmallTileNum=%lu, smallTailDataNum=%lu\n", bigCoreDataNum, finalBigTileNum, bigTailDataNum, smallCoreDataNum, finalSmallTileNum, smallTailDataNum);  
}

template <typename TYPE_X, typename TYPE_Y>
__aicore__ inline void KernelTanhGrad<TYPE_X, TYPE_Y>::CopyIn(int32_t progress)
    { 
    if(0==AscendC::GetBlockIdx())
    printf("Progress=%d\n",progress);
    printf("CopyIn is work start!\n");
    AscendC::LocalTensor<TYPE_X> xLocal = inQueueX.AllocTensor<TYPE_X>();
    AscendC::DataCopy(xLocal, xGm[progress * this->tileDataNum], this->processDataNum);
     if(0==AscendC::GetBlockIdx())
     AscendC::DumpTensor(xLocal,5, 4);    //
    AscendC::LocalTensor<TYPE_X> dxLocal = inQueueX.AllocTensor<TYPE_X>();    
    AscendC::DataCopy(dxLocal, dxGm[progress * this->tileDataNum], this->processDataNum); 
        if(0==AscendC::GetBlockIdx())
          AscendC::DumpTensor(dxLocal,5, 8);//
    inQueueX.EnQue(xLocal);
    inQueueDX.EnQue(dxLocal);
    printf("CopyIn is work end!\n");
}

template <typename TYPE_X, typename TYPE_Y>
__aicore__ inline void KernelTanhGrad<TYPE_X, TYPE_Y>::CopyOut(int32_t progress)
{
    AscendC::LocalTensor<TYPE_Y> yLocal = outQueueY.DeQue<TYPE_Y>();
    AscendC::DataCopy(yGm[progress * this->tileDataNum], yLocal, this->processDataNum);
    outQueueY.FreeTensor(yLocal);
}

template <typename TYPE_X, typename TYPE_Y>
__aicore__ inline void KernelTanhGrad<TYPE_X, TYPE_Y>::Compute(int32_t progress)
{
    AscendC::LocalTensor<TYPE_X> xLocal = inQueueX.DeQue<TYPE_X>();
     //xLocal.Print();
    // printf("xLocal print\n");
    AscendC::LocalTensor<TYPE_X> dxLocal = inQueueDX.DeQue<TYPE_X>();
    AscendC::LocalTensor<TYPE_Y> yLocal = outQueueY.AllocTensor<TYPE_Y>();    
    if constexpr (!std::is_same_v<TYPE_X, float32_t>) {
        AscendC::LocalTensor<float> p1 = tmp1.Get<float>();
        AscendC::Cast(p1, xLocal, AscendC::RoundMode::CAST_NONE, this->processDataNum);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::LocalTensor<float> p2 = tmp2.Get<float>();//转换增加变量dx
        AscendC::Cast(p2, dxLocal, AscendC::RoundMode::CAST_NONE, this->processDataNum);//
        AscendC::PipeBarrier<PIPE_V>();   //        
        AscendC::Mul(p1, p1, p1, this->processDataNum);
        AscendC::Muls(p1, p1, -1.0f, this->processDataNum);  
        AscendC::Adds(p1, p1, 1.0f, this->processDataNum);          
        AscendC::Mul(p1, p1, p2, this->processDataNum);    
       //AscendC::Add(p1, p1, dxLocal, this->processDataNum);
        //AscendC::Abs(p1, p1, this->processDataNum);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(yLocal, p1, AscendC::RoundMode::CAST_CEIL, this->processDataNum);
                printf("compute is not else  end!\n");
    } else {
        AscendC::Mul(yLocal, xLocal, xLocal, this->processDataNum);
        AscendC::Muls(yLocal, yLocal, -1.0f, this->processDataNum);  
        AscendC::Adds(yLocal, yLocal, 1.0f, this->processDataNum);          
        AscendC::Mul(yLocal, yLocal, dxLocal, this->processDataNum);             
      //  AscendC::Abs(yLocal, dxLocal, this->processDataNum);
       // AscendC::Abs(yLocal, xLocal, this->processDataNum);  
        // AscendC::Abs(yLocal, xLocal, this->processDataNum);  
         // AscendC::Abs(yLocal, dxLocal, this->processDataNum);
           if(0==AscendC::GetBlockIdx())
           { AscendC::DumpTensor(xLocal,5, 6);
        printf("compute is else  end!\n");}
    }
    
     // AscendC::Sqrt(yLocal, xLocal, this->processDataNum);
    //AscendC::Add(yLocal, xLocal, dxLocal, this->processDataNum);
    outQueueY.EnQue<TYPE_Y>(yLocal);
    inQueueX.FreeTensor(xLocal);
    //inQueueDX.FreeTensor(dxLocal);
}

template <typename TYPE_X, typename TYPE_Y>
__aicore__ inline void KernelTanhGrad<TYPE_X, TYPE_Y>::Process()
{
   
        // 添加调试输出
    printf("KernelTanhGrad: Process started ok\n");
 
    int32_t loopCount = this->tileNum;
    this->processDataNum = this->tileDataNum;
    printf("loopCount=%lu, processDataNum=%lu\n", loopCount, processDataNum);  
   
    for (int32_t i = 0; i < loopCount - 1; i++) {
        printf("KernelTanhGrad for loop work well\n");  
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
#endif // SQRT_H
