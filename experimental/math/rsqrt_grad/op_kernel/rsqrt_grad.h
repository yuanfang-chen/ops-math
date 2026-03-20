/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file rsqrt_grad.h
 * \brief
 */
 #ifndef __RSQRT_GRAD_H__
 #define __RSQRT_GRAD_H__

 #include "kernel_operator.h"
 #include "kernel_tiling/kernel_tiling.h"
 #include "rsqrt_grad_tiling_data.h"
 #include "rsqrt_grad_tiling_key.h"
 using namespace AscendC;
 
 namespace MyRsqrtGrad { 
 
     constexpr int32_t BUFFER_NUM = 2;
     
     template <typename TYPE_Y, typename TYPE_GRAD_Y,typename TYPE_GRAD_X>
     class KernelRsqrtGrad {
     public:
         __aicore__ inline KernelRsqrtGrad() {}
         
         __aicore__ inline void Init(GM_ADDR y, GM_ADDR grad_y, GM_ADDR grad_x, const RsqrtGradTilingData& tiling_data);
         __aicore__ inline void Process();
     
     private:
         __aicore__ inline void CopyIn(int32_t progress);
         __aicore__ inline void CopyOut(int32_t progress);
         __aicore__ inline void Compute(int32_t progress);
     
     private:
         AscendC::TPipe pipe;
         AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> inQueueY;
         AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> inQueueGradY;
         AscendC::TQue<AscendC::QuePosition::VECOUT, BUFFER_NUM> outQueueGradX;
         
         AscendC::TBuf<AscendC::QuePosition::VECCALC> calcBuf1, calcBuf2, calcBuf3; 
         AscendC::TBuf<AscendC::QuePosition::VECCALC> calcBufInt32,calcBufhalf;
         AscendC::GlobalTensor<TYPE_Y> yGm;
         AscendC::GlobalTensor<TYPE_GRAD_Y> gradyGm;
         AscendC::GlobalTensor<TYPE_GRAD_X> gradxGm;
     
         uint32_t coreDataNum;
         uint32_t globalBufferIndex;
         uint32_t tileNum;
         uint32_t tileDataNum;
         uint32_t tailDataNum;
         uint32_t processDataNum; // 对应之前的 CurrentDataNum
     };
     
     template <typename TYPE_Y, typename TYPE_GRAD_Y,typename TYPE_GRAD_X>
     __aicore__ inline void KernelRsqrtGrad<TYPE_Y, TYPE_GRAD_Y, TYPE_GRAD_X>::Init(GM_ADDR y, GM_ADDR grad_y, GM_ADDR grad_x, const RsqrtGradTilingData& tilingData) {
         ASSERT(GetBlockNum() != 0 && "block dim cant be zero");
         uint32_t CoreId = GetBlockIdx();
         this->tileDataNum = tilingData.tileDataNum; 
         
         if(CoreId < tilingData.tailBlockNum) {
             this->coreDataNum = tilingData.bigCoreDataNum;
             this->tileNum = tilingData.finalbigTileNum;
             this->tailDataNum = tilingData.bigTailDataNum;
             this->globalBufferIndex = CoreId * tilingData.bigCoreDataNum;
         } else {
             this->coreDataNum = tilingData.smallCoreDataNum;
             this->tileNum = tilingData.finalsmallTileNum;
             this->tailDataNum = tilingData.smallTailDataNum;
             // 小核偏移量精确补偿
             this->globalBufferIndex = CoreId * tilingData.bigCoreDataNum - 
                 (tilingData.bigCoreDataNum - tilingData.smallCoreDataNum) * (CoreId - tilingData.tailBlockNum);
         }
     
         yGm.SetGlobalBuffer((__gm__ TYPE_Y*)y + this->globalBufferIndex, this->coreDataNum);
         gradyGm.SetGlobalBuffer((__gm__ TYPE_GRAD_Y*)grad_y + this->globalBufferIndex, this->coreDataNum);
         gradxGm.SetGlobalBuffer((__gm__ TYPE_GRAD_X*)grad_x + this->globalBufferIndex, this->coreDataNum);
     
         pipe.InitBuffer(inQueueY, BUFFER_NUM, this->tileDataNum * sizeof(TYPE_Y));
         pipe.InitBuffer(inQueueGradY, BUFFER_NUM, this->tileDataNum * sizeof(TYPE_GRAD_Y));
         pipe.InitBuffer(outQueueGradX, BUFFER_NUM, this->tileDataNum * sizeof(TYPE_GRAD_X));
     

        if constexpr (!std::is_same_v<TYPE_Y, float>) {
            pipe.InitBuffer(calcBuf1, this->tileDataNum * sizeof(float));
            pipe.InitBuffer(calcBuf2, this->tileDataNum * sizeof(float));
            pipe.InitBuffer(calcBuf3, this->tileDataNum * sizeof(float));
        }

  
        if constexpr (std::is_same_v<TYPE_Y, int8_t>) {
            pipe.InitBuffer(calcBufhalf, this->tileDataNum * sizeof(half)); 
            pipe.InitBuffer(calcBufInt32,this->tileDataNum * sizeof(int32_t));
        }
     }
     
     template <typename TYPE_Y, typename TYPE_GRAD_Y,typename TYPE_GRAD_X>
     __aicore__ inline void KernelRsqrtGrad<TYPE_Y, TYPE_GRAD_Y,TYPE_GRAD_X>::Process() {
         int32_t loopCount = this->tileNum;
         if (loopCount == 0) return;
     
         this->processDataNum = this->tileDataNum;
         for(int32_t i = 0; i < loopCount - 1; i++) {
             CopyIn(i);
             Compute(i);
             CopyOut(i);
         }
         this->processDataNum = this->tailDataNum;
         CopyIn(loopCount - 1);
         Compute(loopCount - 1);
         CopyOut(loopCount - 1);
     }
     
     template <typename TYPE_Y, typename TYPE_GRAD_Y,typename TYPE_GRAD_X>
     __aicore__ inline void KernelRsqrtGrad<TYPE_Y,TYPE_GRAD_Y,TYPE_GRAD_X>::CopyIn(int32_t progress) {
         AscendC::LocalTensor<TYPE_Y> yLocal = inQueueY.AllocTensor<TYPE_Y>();
         AscendC::LocalTensor<TYPE_GRAD_Y> grad_yLocal = inQueueGradY.AllocTensor<TYPE_GRAD_Y>();
     
         AscendC::DataCopy(yLocal, yGm[progress * this->tileDataNum], this->processDataNum);
         AscendC::DataCopy(grad_yLocal, gradyGm[progress * this->tileDataNum], this->processDataNum);
     
         inQueueY.EnQue(yLocal);
         inQueueGradY.EnQue(grad_yLocal);
     }
     
     template <typename TYPE_Y, typename TYPE_GRAD_Y,typename TYPE_GRAD_X>
     __aicore__ inline void KernelRsqrtGrad<TYPE_Y, TYPE_GRAD_Y,TYPE_GRAD_X>::Compute(int32_t progress) {

     
         // grad_x = -0.5 * grad_y * y^3 
         if constexpr (std::is_same_v<TYPE_Y, float>) {
            AscendC::LocalTensor<TYPE_Y> yLocal = inQueueY.DeQue<TYPE_Y>();
            AscendC::LocalTensor<TYPE_GRAD_Y> grad_yLocal = inQueueGradY.DeQue<TYPE_GRAD_Y>();
            AscendC::LocalTensor<TYPE_GRAD_X> grad_xLocal = outQueueGradX.AllocTensor<TYPE_GRAD_X>();
            AscendC::Mul(grad_xLocal, yLocal, yLocal, this->processDataNum);
            AscendC::Mul(grad_xLocal, grad_xLocal, yLocal, this->processDataNum);
            AscendC::Mul(grad_xLocal, grad_xLocal, grad_yLocal, this->processDataNum);
            AscendC::Muls(grad_xLocal, grad_xLocal, static_cast<TYPE_Y>(-0.5), this->processDataNum);
            outQueueGradX.EnQue(grad_xLocal);
            inQueueY.FreeTensor(yLocal);
            inQueueGradY.FreeTensor(grad_yLocal);
         }
         else if constexpr (std::is_same_v<TYPE_Y, half>) {
            AscendC::LocalTensor<TYPE_Y> yLocal = inQueueY.DeQue<TYPE_Y>();
            AscendC::LocalTensor<TYPE_GRAD_Y> grad_yLocal = inQueueGradY.DeQue<TYPE_GRAD_Y>();
            AscendC::LocalTensor<TYPE_GRAD_X> grad_xLocal = outQueueGradX.AllocTensor<TYPE_GRAD_X>();
            AscendC::LocalTensor<float> expr1 = calcBuf1.Get<float>();
            AscendC::LocalTensor<float> expr2 = calcBuf2.Get<float>();


            AscendC::Cast(expr1, yLocal, AscendC::RoundMode::CAST_NONE, this->processDataNum);
            AscendC::Mul(expr2, expr1, expr1, this->processDataNum); // y^2
            AscendC::Mul(expr2, expr2, expr1, this->processDataNum); // y^2
            AscendC::Cast(expr1, grad_yLocal, AscendC::RoundMode::CAST_NONE, this->processDataNum);
            AscendC::Mul(expr2, expr2, expr1, this->processDataNum); // y^3 * grad_y
            AscendC::Muls(expr2, expr2, static_cast<float>(-0.5), this->processDataNum); 
            AscendC::Cast(grad_xLocal, expr2, AscendC::RoundMode::CAST_RINT, this->processDataNum);
            outQueueGradX.EnQue(grad_xLocal);
            inQueueY.FreeTensor(yLocal);
            inQueueGradY.FreeTensor(grad_yLocal);
         }
         else if constexpr(std::is_same_v<TYPE_Y, bfloat16_t>)
         {
            AscendC::LocalTensor<TYPE_Y> yLocal = inQueueY.DeQue<TYPE_Y>();
            AscendC::LocalTensor<TYPE_GRAD_Y> grad_yLocal = inQueueGradY.DeQue<TYPE_GRAD_Y>();
            AscendC::LocalTensor<TYPE_GRAD_X> grad_xLocal = outQueueGradX.AllocTensor<TYPE_GRAD_X>();
            AscendC::LocalTensor<float> expr1 = calcBuf1.Get<float>();
            AscendC::LocalTensor<float> expr2 = calcBuf2.Get<float>();


            AscendC::Cast(expr1, yLocal, AscendC::RoundMode::CAST_NONE, this->processDataNum);
            AscendC::Mul(expr2, expr1, expr1, this->processDataNum); // y^2
            AscendC::Mul(expr2, expr2, expr1, this->processDataNum); // y^2
            AscendC::Cast(expr1, grad_yLocal, AscendC::RoundMode::CAST_NONE, this->processDataNum);
            AscendC::Mul(expr2, expr2, expr1, this->processDataNum); // y^3 * grad_y
            AscendC::Muls(expr2, expr2, static_cast<float>(-0.5), this->processDataNum); 
            AscendC::Cast(grad_xLocal, expr2, AscendC::RoundMode::CAST_RINT, this->processDataNum);
            outQueueGradX.EnQue(grad_xLocal);
            inQueueY.FreeTensor(yLocal);
            inQueueGradY.FreeTensor(grad_yLocal);
         }
         else if constexpr (std::is_same_v<TYPE_Y,int8_t>)
         {
            AscendC::LocalTensor<TYPE_Y> yLocal = inQueueY.DeQue<TYPE_Y>();
            AscendC::LocalTensor<TYPE_GRAD_Y> grad_yLocal = inQueueGradY.DeQue<TYPE_GRAD_Y>();
            AscendC::LocalTensor<TYPE_GRAD_X> grad_xLocal = outQueueGradX.AllocTensor<TYPE_GRAD_X>();
            AscendC::LocalTensor<half> expr1 = calcBufhalf.Get<half>();
            AscendC::LocalTensor<float> expr2 = calcBuf1.Get<float>();
            AscendC::LocalTensor<float> expr3 = calcBuf2.Get<float>();
            AscendC::LocalTensor<int32_t> int32Local = calcBufInt32.Get<int32_t>();

            AscendC::Cast(expr1, yLocal, AscendC::RoundMode::CAST_NONE, this->processDataNum);
            AscendC::Cast(expr2, expr1, AscendC::RoundMode::CAST_NONE, this->processDataNum);

            AscendC::Mul(expr3, expr2, expr2, this->processDataNum); // y^2
            AscendC::Mul(expr3, expr3, expr2, this->processDataNum); // y^3

            AscendC::Cast(expr1, grad_yLocal, AscendC::RoundMode::CAST_NONE, this->processDataNum);
            AscendC::Cast(expr2, expr1, AscendC::RoundMode::CAST_NONE, this->processDataNum);
            AscendC::Mul(expr3, expr3, expr2, this->processDataNum); // 
            AscendC::Muls(expr3,expr3,static_cast<float>(-0.5), this->processDataNum);

            AscendC::LocalTensor<int32_t> maskLocal= calcBuf1.Get<int32_t>();
            AscendC::Cast(int32Local, expr3, AscendC::RoundMode::CAST_TRUNC, this->processDataNum);
            AscendC::Duplicate(maskLocal,static_cast<int32_t>(255),this->processDataNum);
            AscendC::And(int32Local,int32Local,maskLocal,this->processDataNum);
            AscendC::ShiftLeft(maskLocal.ReinterpretCast<uint32_t>(), int32Local.ReinterpretCast<uint32_t>(), static_cast<uint32_t>(24), this->processDataNum);
            AscendC::ShiftRight(int32Local, maskLocal, static_cast<int32_t>(24), this->processDataNum);

            AscendC::Cast(expr2, int32Local, AscendC::RoundMode::CAST_NONE, this->processDataNum);
            AscendC::Cast(expr1, expr2, AscendC::RoundMode::CAST_NONE, this->processDataNum);             
            AscendC::Cast(grad_xLocal, expr1, AscendC::RoundMode::CAST_TRUNC, this->processDataNum);
            outQueueGradX.EnQue(grad_xLocal);
            inQueueY.FreeTensor(yLocal);
            inQueueGradY.FreeTensor(grad_yLocal);

             
         }
         else {

            AscendC::LocalTensor<TYPE_GRAD_X> grad_xLocal = outQueueGradX.AllocTensor<TYPE_GRAD_X>();
            AscendC::Duplicate(grad_xLocal, static_cast<int32_t>(-0.5), this->processDataNum);
            outQueueGradX.EnQue(grad_xLocal);


         }
 
     }
     
     
     template <typename TYPE_Y, typename TYPE_GRAD_Y,typename TYPE_GRAD_X>
     __aicore__ inline void KernelRsqrtGrad<TYPE_Y,TYPE_GRAD_Y,TYPE_GRAD_X>::CopyOut(int32_t progress) {
         AscendC::LocalTensor<TYPE_GRAD_X> grad_xLocal = outQueueGradX.DeQue<TYPE_GRAD_X>();
         AscendC::DataCopy(gradxGm[progress * this->tileDataNum], grad_xLocal, this->processDataNum);
         outQueueGradX.FreeTensor(grad_xLocal);
     }
     
     } // namespace MyRsqrtGrad
     #endif // RSQRT_GRAD_H
 