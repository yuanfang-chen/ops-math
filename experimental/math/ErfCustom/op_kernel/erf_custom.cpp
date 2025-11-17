/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * @file erf_custom.cpp
 */
#define K_MAX_SHAPE_DIM 0
#include "kernel_operator.h"

constexpr int32_t BUFFER_NUM = 2;

template <class T>
class KernelErfCustom
{
public:
    __aicore__ inline KernelErfCustom() {}
    __aicore__ inline void Init(GM_ADDR x,
                                GM_ADDR y,
                                uint32_t smallCoreDataNum,
                                uint32_t bigCoreDataNum,
                                uint32_t bigCoreLoopNum,
                                uint32_t smallCoreLoopNum,
                                uint32_t ubPartDataNum,
                                uint32_t smallCoreTailDataNum,
                                uint32_t bigCoreTailDataNum,
                                uint32_t tailBlockNum,
                                AscendC::TPipe* pipe)
    {
        uint32_t coreNum = AscendC::GetBlockIdx();
        uint32_t globalBufferIndex = bigCoreDataNum * coreNum;
        this->ubPartDataNum = ubPartDataNum;
        if (coreNum < tailBlockNum) {
                this->coreDataNum = bigCoreDataNum;
                this->tileNum = bigCoreLoopNum;
                this->tailDataNum = bigCoreTailDataNum;
        } else {
                this->coreDataNum = smallCoreDataNum;
                this->tileNum = smallCoreLoopNum;
                this->tailDataNum = smallCoreTailDataNum;
                globalBufferIndex -= (bigCoreDataNum - smallCoreDataNum) * (coreNum - tailBlockNum);
            }
        
        xGm.SetGlobalBuffer((__gm__ T*)x + globalBufferIndex, this->coreDataNum);
        yGm.SetGlobalBuffer((__gm__ T*)y + globalBufferIndex, this->coreDataNum);
        pipe->InitBuffer(inQueueX, BUFFER_NUM, this->ubPartDataNum * sizeof(T));
        pipe->InitBuffer(outQueueY, BUFFER_NUM, this->ubPartDataNum * sizeof(T));
        pipe->InitBuffer(tmpBuf, this->ubPartDataNum * sizeof(float));
        if constexpr (!std::is_same_v<T, float>) {
            pipe->InitBuffer(xBuf, this->ubPartDataNum * sizeof(float));
            pipe->InitBuffer(yBuf, this->ubPartDataNum * sizeof(float));
        }
    }

    __aicore__ inline void Process()
    {
        int32_t loopCount = this->tileNum;
        this->processDataNum = this->ubPartDataNum;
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

private:
    __aicore__ inline void CopyIn(int32_t progress)
    {
        AscendC::LocalTensor<T> xLocal = inQueueX.AllocTensor<T>();
        AscendC::DataCopy(xLocal, xGm[progress * this->ubPartDataNum], this->processDataNum);
        inQueueX.EnQue(xLocal);
    }

    __aicore__ inline void Compute(int32_t progress)
    {
        AscendC::LocalTensor<float> xLocal, yLocal;
        if constexpr (std::is_same_v<T, float>) {
            xLocal = inQueueX.DeQue<float>();
            yLocal = outQueueY.AllocTensor<float>();
         } else {
            xLocal = xBuf.Get<float>();
            AscendC::LocalTensor<T> xOrigin = inQueueX.DeQue<T>();
            AscendC::Cast(xLocal, xOrigin, AscendC::RoundMode::CAST_NONE, this->processDataNum);
            inQueueX.FreeTensor(xOrigin);
            yLocal = yBuf.Get<float>();
        }
  
        AscendC::LocalTensor<float> x2 = tmpBuf.Get<float>();
        
        // 直接内联erf计算逻辑，消除策略类调用开销
        /*---------- 2. clamp ----------*/
        AscendC::Mins(xLocal, xLocal, (float)3.92, this->processDataNum);
        AscendC::Maxs(xLocal, xLocal, (float)-3.92, this->processDataNum);

        /*---------- 3. x² ----------*/
        AscendC::Mul(x2, xLocal, xLocal, this->processDataNum);
        /*---------- 4. 分子 P(x²)*x ----------*/
        AscendC::Muls(yLocal, x2, (float)0.053443748819, this->processDataNum);
        AscendC::Adds(yLocal, yLocal, (float)7.5517016694, this->processDataNum);
        AscendC::Mul(yLocal, yLocal, x2, this->processDataNum);
        AscendC::Adds(yLocal, yLocal, (float)101.62808918, this->processDataNum);
        AscendC::Mul(yLocal, yLocal, x2, this->processDataNum);
        AscendC::Adds(yLocal, yLocal, (float)1393.8061484, this->processDataNum);
        AscendC::Mul(yLocal, yLocal, x2, this->processDataNum);
        AscendC::Adds(yLocal, yLocal, (float)5063.7915060, this->processDataNum);
        AscendC::Mul(yLocal, yLocal, x2, this->processDataNum);
        AscendC::Adds(yLocal, yLocal, (float)29639.384698, this->processDataNum);
        AscendC::Mul(yLocal, yLocal, xLocal, this->processDataNum); // yLocal = numer

        /*---------- 5. 分母 Q(x²) ----------*/
        AscendC::Adds(xLocal, x2, (float)31.212858877, this->processDataNum);
        AscendC::Mul(xLocal, xLocal, x2, this->processDataNum);
        AscendC::Adds(xLocal, xLocal, (float)398.56963806, this->processDataNum);
        AscendC::Mul(xLocal, xLocal, x2, this->processDataNum);
        AscendC::Adds(xLocal, xLocal, (float)3023.1248150, this->processDataNum);
        AscendC::Mul(xLocal, xLocal, x2, this->processDataNum);
        AscendC::Adds(xLocal, xLocal, (float)13243.365831, this->processDataNum);
        AscendC::Mul(xLocal, xLocal, x2, this->processDataNum);
        AscendC::Adds(xLocal, xLocal, (float)26267.224157, this->processDataNum); // x2 = denom

        /*---------- 6. erf = numer / denom ----------*/
        AscendC::Div(yLocal, yLocal, xLocal, this->processDataNum);

        if constexpr (std::is_same_v<T, float>) {
            outQueueY.EnQue(yLocal);
            inQueueX.FreeTensor(xLocal);
        } else {
            AscendC::LocalTensor<T> yTarget = outQueueY.AllocTensor<T>();
            AscendC::Cast(yTarget, yLocal, AscendC::RoundMode::CAST_RINT, this->processDataNum);
            outQueueY.EnQue(yTarget);
        }
    }

    __aicore__ inline void CopyOut(int32_t progress)
    {
        AscendC::LocalTensor<T> yLocal = outQueueY.DeQue<T>();
        AscendC::DataCopy(yGm[progress * this->ubPartDataNum], yLocal, this->processDataNum);
        outQueueY.FreeTensor(yLocal);
    }

private:
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inQueueX;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outQueueY;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> xBuf, yBuf, tmpBuf;
    AscendC::GlobalTensor<T> xGm;
    AscendC::GlobalTensor<T> yGm;

    uint32_t coreDataNum;
    uint32_t tileNum;
    uint32_t ubPartDataNum;
    uint32_t tailDataNum;
    uint32_t processDataNum;
};

extern "C" __global__ __aicore__ void erf_custom(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tiling_data, tiling);

    KernelErfCustom<DTYPE_X> op;
    AscendC::TPipe pipe;
  
    op.Init(x,y,tiling_data.smallCoreDataNum,tiling_data.bigCoreDataNum,
                      tiling_data.bigCoreLoopNum,
                      tiling_data.smallCoreLoopNum,
                      tiling_data.ubPartDataNum,
                      tiling_data.smallCoreTailDataNum,
                      tiling_data.bigCoreTailDataNum,
                      tiling_data.tailBlockNum,
                      &pipe);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_VECTOR_CORE); 
    op.Process();
}



