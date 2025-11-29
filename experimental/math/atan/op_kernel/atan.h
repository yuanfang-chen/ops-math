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
 * \file atan.h
 * \brief
 */
#ifndef ATAN_H
#define ATAN_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "atan_tiling_data.h"
#include "atan_tiling_key.h"

namespace NsAtan {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr float  CONST_POS_ONE = 1.0f;
constexpr float  CONST_POS_NEG_ONE = -1.0f;
constexpr float  TAN_PI_BY_EIGHT = 0.4142135623730950;
constexpr float  NEG_TAN_PI_BY_EIGHT = -0.4142135623730950;
constexpr float TAYLOR[] = {
    1.0f, -1.0f/3, 1.0f/5, -1.0f/7, 1.0f/9, -1.0f/11, 1.0f/13
};
constexpr float const_pi_by_eight = 0.39269908169872415480783042290994;
constexpr float const_pi_by_four = 0.78539816339744830961566084581988;


template <typename T>
class Atan {
public:
    __aicore__ inline Atan(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const AtanTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int32_t progress);
    __aicore__ inline void CopyOut(int32_t progress);
    __aicore__ inline void Compute(int32_t progress);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;

    TBuf<QuePosition::VECCALC>  compare_bits;
    TBuf<QuePosition::VECCALC>  tmp1, tmp2, tmp3, tmp4, tmp_xLocal, tmp_yLocal, tmp_sign;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int32_t coreDataNum = 0;
    int32_t tileNum = 0;
    int32_t tileDataNum = 0;
    int32_t tailDataNum = 0;
    int32_t processDataNum = 0;

};

template <typename T>
__aicore__ inline void Atan<T>::Init(GM_ADDR x, GM_ADDR y, const AtanTilingData* tilingData)
{   
    ASSERT(AscendC::GetBlockNum() != 0 && "block dim can not be zero"); 
    uint32_t coreNum = AscendC::GetBlockIdx();
    uint32_t globalBufferIndex = tilingData->bigCoreDataNum * AscendC::GetBlockIdx();
    this->tileDataNum = tilingData->tileDataNum;

    if (coreNum <  tilingData->tailBlockNum){
        this->coreDataNum = tilingData->bigCoreDataNum;
        this->tileNum = tilingData->finalBigTileNum;
        this->tailDataNum = tilingData->bigTailDataNum;
    }
    else
    {
        this->coreDataNum = tilingData->smallCoreDataNum;
        this->tileNum = tilingData->finalSmallTileNum;
        this->tailDataNum = tilingData->smallTailDataNum;
        globalBufferIndex -= (tilingData->bigCoreDataNum - tilingData->smallCoreDataNum) * (AscendC::GetBlockIdx() -  tilingData->tailBlockNum);
    }
    inputGMX.SetGlobalBuffer((__gm__ T*)x + globalBufferIndex, this->coreDataNum);
    outputGMY.SetGlobalBuffer((__gm__ T*)y + globalBufferIndex, this->coreDataNum);

    pipe.InitBuffer(inputQueueX, BUFFER_NUM, this->tileDataNum * sizeof(T));
    pipe.InitBuffer(outputQueueY, BUFFER_NUM, this->tileDataNum * sizeof(T));
    pipe.InitBuffer(tmp1, this->tileDataNum * sizeof(float));
    pipe.InitBuffer(tmp2, this->tileDataNum * sizeof(float));
    pipe.InitBuffer(tmp3, this->tileDataNum * sizeof(float));
    pipe.InitBuffer(tmp4, this->tileDataNum * sizeof(float));
    pipe.InitBuffer(compare_bits, this->tileDataNum * sizeof(uint8_t));  
    pipe.InitBuffer(tmp_sign, this->tileDataNum * sizeof(float));
    if constexpr (std::is_same_v<T, half> || std::is_same_v<T, bfloat16_t>){   
        pipe.InitBuffer(tmp_xLocal, this->tileDataNum * sizeof(float));
        pipe.InitBuffer(tmp_yLocal, this->tileDataNum * sizeof(float));
    }
}

template <typename T>
__aicore__ inline void Atan<T>::CopyIn(int32_t progress)
{
    AscendC::LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    AscendC::DataCopy(xLocal, inputGMX[progress * this->tileDataNum], this->processDataNum);
    inputQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void Atan<T>::CopyOut(int32_t progress)
{
    AscendC::LocalTensor<T> yLocal = outputQueueY.DeQue<T>();
    AscendC::DataCopy(outputGMY[progress * this->tileDataNum], yLocal, this->processDataNum);
    outputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Atan<T>::Compute(int32_t progress)
{
    AscendC::LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    AscendC::LocalTensor<T> yLocal = outputQueueY.AllocTensor<T>();

    auto p1 = tmp1.Get<float>();
    auto p2 = tmp2.Get<float>();
    auto p3 = tmp3.Get<float>();
    auto p4 = tmp4.Get<float>();
    auto bits = compare_bits.Get<uint8_t>();
    auto sign = tmp_sign.Get<float>();

    if constexpr (std::is_same_v<T, half> || std::is_same_v<T, bfloat16_t>){  
        auto xLocal_f = tmp_xLocal.Get<float>();
        auto yLocal_f = tmp_yLocal.Get<float>();     
        Cast(xLocal_f, xLocal, RoundMode::CAST_NONE, this->processDataNum);

        //tansfer xLocal_f to [-16354 , 16354] 
        Duplicate(p1, static_cast<float>(16354.0), this->processDataNum); 
        Compare(bits, xLocal_f, p1, CMPMODE::LT, this->processDataNum);
        Select(p2, bits, xLocal_f, p1, SELMODE::VSEL_TENSOR_TENSOR_MODE, this->processDataNum); 
        Duplicate(p3, static_cast<float>(-16354.0), this->processDataNum);
        Compare(bits, p2, p3, CMPMODE::GT, this->processDataNum);
        Select(xLocal_f, bits, p2, p3, SELMODE::VSEL_TENSOR_TENSOR_MODE, this->processDataNum);

        //tansfer xLocal_f to [0, 16354] 
        Duplicate(p1, static_cast<float>(0.0), this->processDataNum); 
        Compare(bits, xLocal_f, p1, CMPMODE::LT, this->processDataNum);
        Duplicate(p3, static_cast<float>(-1.0), this->processDataNum); 
        Duplicate(p4, static_cast<float>(1.0), this->processDataNum); 
        Select(sign, bits, p3, p4, SELMODE::VSEL_TENSOR_TENSOR_MODE, this->processDataNum); 
        Abs(xLocal_f, xLocal_f, this->processDataNum);

        // p1=|(x-1)/(x+1)| when |x|>=1  xLocal_f=x when |x|<1 
        Adds(p2, xLocal_f, CONST_POS_NEG_ONE, this->processDataNum);  //x-1
        Adds(p1, xLocal_f, CONST_POS_ONE, this->processDataNum);  //x+1
        Div(p1, p2, p1, this->processDataNum);        
        Abs(p1, p1, this->processDataNum);

        // _do_taylor(xLocal_f)   
        Muls(p3, xLocal_f, TAN_PI_BY_EIGHT, this->processDataNum);
        Adds(p3, p3, CONST_POS_ONE, this->processDataNum);
        Adds(p2, xLocal_f, NEG_TAN_PI_BY_EIGHT, this->processDataNum);
        Div(p3, p2, p3, this->processDataNum);
        Abs(p3, p3, this->processDataNum);
        Adds(p4, p3, static_cast<float>(0.0), this->processDataNum);  //p4 = p3 = data 
        Mul(p2, p3, p3, this->processDataNum);  //p2 = square_data = data * data
        Muls(p3, p2, static_cast<float>(TAYLOR[6]),  this->processDataNum);
        Adds(p3, p3, TAYLOR[5], this->processDataNum);
        Mul(p3, p3, p2, this->processDataNum);
        Adds(p3, p3, TAYLOR[4], this->processDataNum);
        Mul(p3, p3, p2, this->processDataNum);
        Adds(p3, p3, TAYLOR[3], this->processDataNum);
        Mul(p3, p3, p2, this->processDataNum);
        Adds(p3, p3, TAYLOR[2], this->processDataNum);
        Mul(p3, p3, p2, this->processDataNum);
        Adds(p3, p3, TAYLOR[1], this->processDataNum);
        Mul(p3, p3, p2, this->processDataNum);
        Adds(p3, p3, TAYLOR[0], this->processDataNum);
        Mul(p3, p3, p4, this->processDataNum);
        Adds(p4, p3, const_pi_by_eight, this->processDataNum);  //p4 = res 
        Mul(p2, xLocal_f, xLocal_f, this->processDataNum);  //p2 = square_data = input_data * input_data
        Muls(p3, p2, static_cast<float>(TAYLOR[4]), this->processDataNum);
        Adds(p3, p3, TAYLOR[3], this->processDataNum);
        Mul(p3, p3, p2, this->processDataNum);
        Adds(p3, p3, TAYLOR[2], this->processDataNum);
        Mul(p3, p3, p2, this->processDataNum);
        Adds(p3, p3, TAYLOR[1], this->processDataNum);
        Mul(p3, p3, p2, this->processDataNum);
        Adds(p3, p3, TAYLOR[0], this->processDataNum);
        Mul(p3, p3, xLocal_f, this->processDataNum);   //p3 = res2
        //res = tbe.vmin(res, res2)
        Min(xLocal_f, p4, p3, this->processDataNum);   //xLocal_f = _do_taylor(xLocal_f) 

        // _do_taylor(p1)  
        Muls(p3, p1, TAN_PI_BY_EIGHT, this->processDataNum);
        Adds(p3, p3, CONST_POS_ONE, this->processDataNum);
        Adds(p2, p1, NEG_TAN_PI_BY_EIGHT, this->processDataNum);
        Div(p3, p2, p3, this->processDataNum);
        Abs(p3, p3, this->processDataNum);
        Adds(p4, p3, static_cast<float>(0.0), this->processDataNum);  //p4 = p3 = data 
        Mul(p2, p3, p3, this->processDataNum);  //p2 = square_data = data * data
        Muls(p3, p2, static_cast<float>(TAYLOR[6]), this->processDataNum);
        Mul(p3, p3, p2, this->processDataNum);
        Adds(p3, p3, TAYLOR[5], this->processDataNum);
        Mul(p3, p3, p2, this->processDataNum);
        Adds(p3, p3, TAYLOR[4], this->processDataNum);
        Mul(p3, p3, p2, this->processDataNum);
        Adds(p3, p3, TAYLOR[3], this->processDataNum);
        Mul(p3, p3, p2, this->processDataNum);
        Adds(p3, p3, TAYLOR[2], this->processDataNum);
        Mul(p3, p3, p2, this->processDataNum);
        Adds(p3, p3, TAYLOR[1], this->processDataNum);
        Mul(p3, p3, p2, this->processDataNum);
        Adds(p3, p3, TAYLOR[0], this->processDataNum);
        Mul(p3, p3, p4, this->processDataNum);
        Adds(p4, p3, const_pi_by_eight, this->processDataNum);  //p4 = res 
        Mul(p2, p1, p1, this->processDataNum);  //p2 = square_data = input_data * input_data
        Muls(p3, p2, static_cast<float>(TAYLOR[4]), this->processDataNum);
        Mul(p3, p3, p2, this->processDataNum);
        Adds(p3, p3, TAYLOR[3], this->processDataNum);
        Mul(p3, p3, p2, this->processDataNum);
        Adds(p3, p3, TAYLOR[2], this->processDataNum);
        Mul(p3, p3, p2, this->processDataNum);
        Adds(p3, p3, TAYLOR[1], this->processDataNum);
        Mul(p3, p3, p2, this->processDataNum);
        Adds(p3, p3, TAYLOR[0], this->processDataNum);
        Mul(p3, p3, p1, this->processDataNum);   //p3 = res2
        //res = tbe.vmin(res, res2)
        Min(p4, p4, p3, this->processDataNum);   //p4 = _do_taylor(p1) 

        Adds(p4, p4, const_pi_by_four, this->processDataNum);
        Min(p4, xLocal_f, p4, this->processDataNum);
        Mul(yLocal_f, p4, sign, this->processDataNum);        
        Cast(yLocal, yLocal_f, RoundMode::CAST_RINT, this->processDataNum);

    }
    else if constexpr (std::is_same_v<T, float>){
        //tansfer xLocal to [-16354 , 16354] 
        Duplicate(p1, static_cast<float>(16354.0), this->processDataNum); 
        Compare(bits, xLocal, p1, CMPMODE::LT, this->processDataNum);
        Select(p2, bits, xLocal, p1, SELMODE::VSEL_TENSOR_TENSOR_MODE, this->processDataNum); 
        Duplicate(p3, static_cast<float>(-16354.0), this->processDataNum);
        Compare(bits, p2, p3, CMPMODE::GT, this->processDataNum);
        Select(xLocal, bits, p2, p3, SELMODE::VSEL_TENSOR_TENSOR_MODE, this->processDataNum);

        //tansfer xLocal to [0, 16354] 
        Duplicate(p1, static_cast<float>(0.0), this->processDataNum); 
        Compare(bits, xLocal, p1, CMPMODE::LT, this->processDataNum);
        Duplicate(p3, static_cast<float>(-1.0), this->processDataNum); 
        Duplicate(p4, static_cast<float>(1.0), this->processDataNum); 
        Select(sign, bits, p3, p4, SELMODE::VSEL_TENSOR_TENSOR_MODE, this->processDataNum); 
        Abs(xLocal, xLocal, this->processDataNum);
        
        // p1=|(x-1)/(x+1)| when |x|>=1  xLocal=x when |x|<1
        Adds(p2, xLocal, CONST_POS_NEG_ONE, this->processDataNum);  //x-1
        Adds(p1, xLocal, CONST_POS_ONE, this->processDataNum);  //x+1
        Div(p1, p2, p1, this->processDataNum);
        Abs(p1, p1, this->processDataNum);

        // _do_taylor(xLocal) 
        Muls(p3, xLocal, TAN_PI_BY_EIGHT, this->processDataNum);
        Adds(p3, p3, CONST_POS_ONE, this->processDataNum);
        Adds(p2, xLocal, NEG_TAN_PI_BY_EIGHT, this->processDataNum);
        Div(p3, p2, p3, this->processDataNum);
        Abs(p3, p3, this->processDataNum);
        Adds(p4, p3, static_cast<float>(0.0), this->processDataNum);  //p4 = p3 = data 
        Mul(p2, p3, p3, this->processDataNum);  //p2 = square_data = data * data
        Muls(p3, p2, static_cast<float>(TAYLOR[6]),  this->processDataNum);
        Adds(p3, p3, TAYLOR[5], this->processDataNum);
        Mul(p3, p3, p2, this->processDataNum);
        Adds(p3, p3, TAYLOR[4], this->processDataNum);
        Mul(p3, p3, p2, this->processDataNum);
        Adds(p3, p3, TAYLOR[3], this->processDataNum);
        Mul(p3, p3, p2, this->processDataNum);
        Adds(p3, p3, TAYLOR[2], this->processDataNum);
        Mul(p3, p3, p2, this->processDataNum);
        Adds(p3, p3, TAYLOR[1], this->processDataNum);
        Mul(p3, p3, p2, this->processDataNum);
        Adds(p3, p3, TAYLOR[0], this->processDataNum);
        Mul(p3, p3, p4, this->processDataNum);
        Adds(p4, p3, const_pi_by_eight, this->processDataNum);  //p4 = res 
        Mul(p2, xLocal, xLocal, this->processDataNum);  //p2 = square_data = input_data * input_data
        Muls(p3, p2, static_cast<float>(TAYLOR[4]),  this->processDataNum);
        Adds(p3, p3, TAYLOR[3], this->processDataNum);
        Mul(p3, p3, p2, this->processDataNum);
        Adds(p3, p3, TAYLOR[2], this->processDataNum);
        Mul(p3, p3, p2, this->processDataNum);
        Adds(p3, p3, TAYLOR[1], this->processDataNum);
        Mul(p3, p3, p2, this->processDataNum);
        Adds(p3, p3, TAYLOR[0], this->processDataNum);
        Mul(p3, p3, xLocal, this->processDataNum);   //p3 = res2
        //res = tbe.vmin(res, res2)
        Min(xLocal, p4, p3, this->processDataNum);   //xLocal = _do_taylor(xLocal) 

        // _do_taylor(p1)  
        Muls(p3, p1, TAN_PI_BY_EIGHT, this->processDataNum);
        Adds(p3, p3, CONST_POS_ONE, this->processDataNum);
        Adds(p2, p1, NEG_TAN_PI_BY_EIGHT, this->processDataNum);
        Div(p3, p2, p3, this->processDataNum);
        Abs(p3, p3, this->processDataNum);
        Adds(p4, p3, static_cast<float>(0.0), this->processDataNum);  //p4 = p3 = data 
        Mul(p2, p3, p3, this->processDataNum);  //p2 = square_data = data * data
        Muls(p3, p2, static_cast<float>(TAYLOR[6]),  this->processDataNum);
        Adds(p3, p3, TAYLOR[5], this->processDataNum);
        Mul(p3, p3, p2, this->processDataNum);
        Adds(p3, p3, TAYLOR[4], this->processDataNum);
        Mul(p3, p3, p2, this->processDataNum);
        Adds(p3, p3, TAYLOR[3], this->processDataNum);
        Mul(p3, p3, p2, this->processDataNum);
        Adds(p3, p3, TAYLOR[2], this->processDataNum);
        Mul(p3, p3, p2, this->processDataNum);
        Adds(p3, p3, TAYLOR[1], this->processDataNum);
        Mul(p3, p3, p2, this->processDataNum);
        Adds(p3, p3, TAYLOR[0], this->processDataNum);
        Mul(p3, p3, p4, this->processDataNum);
        Adds(p4, p3, const_pi_by_eight, this->processDataNum);  //p4 = res 
        Mul(p2, p1, p1, this->processDataNum);  //p2 = square_data = input_data * input_data
        Muls(p3, p2, static_cast<float>(TAYLOR[4]),  this->processDataNum);
        Adds(p3, p3, TAYLOR[3], this->processDataNum);
        Mul(p3, p3, p2, this->processDataNum);
        Adds(p3, p3, TAYLOR[2], this->processDataNum);
        Mul(p3, p3, p2, this->processDataNum);
        Adds(p3, p3, TAYLOR[1], this->processDataNum);
        Mul(p3, p3, p2, this->processDataNum);
        Adds(p3, p3, TAYLOR[0], this->processDataNum);
        Mul(p3, p3, p1, this->processDataNum);   //p3 = res2
        //res = tbe.vmin(res, res2)
        Min(p4, p4, p3, this->processDataNum);   //p4 = _do_taylor(p1) 

        Adds(p4, p4, const_pi_by_four, this->processDataNum);
        Min(p4, xLocal, p4, this->processDataNum);
        Mul(yLocal, p4, sign, this->processDataNum);
    }

    outputQueueY.EnQue<T>(yLocal);
    inputQueueX.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void Atan<T>::Process()
{
    int32_t loopCount = this->tileNum ;
    this->processDataNum = this->tileDataNum;
    for (int32_t i = 0; i < loopCount; i++) {
        if( i == loopCount - 1){
            this->processDataNum = this->tailDataNum;
        }
        CopyIn(i);
        Compute(i);
        CopyOut(i);
    }
}

} // namespace NsAtan
#endif // ATAN_H