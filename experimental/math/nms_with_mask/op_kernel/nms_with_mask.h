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
 * \file nms_with_mask.h
 * \brief
 */
#ifndef NMS_WITH_MASK_H
#define NMS_WITH_MASK_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "nms_with_mask_tiling_data.h"
#include "nms_with_mask_tiling_key.h"

namespace NsNMSWithMask {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 1;

template <typename T>
class NMSWithMask {
public:
    __aicore__ inline NMSWithMask(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, const NMSWithMaskTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn();
    __aicore__ inline void CopyOut();
    __aicore__ inline void Compute();

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueY;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueZ;
    TBuf<QuePosition::VECCALC> tmpBuffer;
    GlobalTensor<T> inputGMX;
    GlobalTensor<T> inputGMY;
    GlobalTensor<uint8_t> outputGMZ;

    int64_t rawLength;

    int64_t totalLength;
    int64_t scoresLength;
    int64_t outLength;
    
    float iou_threshold;
    float scores_threshold;
};

template <typename T>
__aicore__ inline void NMSWithMask<T>::Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, const NMSWithMaskTilingData* tilingData)
{   
    rawLength = tilingData->totalLength;
    totalLength = (tilingData->totalLength + 7) / 8 * 8;
    scoresLength = ((tilingData->totalLength / 4) + 7)/ 8 * 8;
    outLength = ((tilingData->totalLength / 4) + 31)/ 32 * 32;

    iou_threshold = tilingData->iou_threshold;
    scores_threshold = tilingData->scores_threshold;

    inputGMX.SetGlobalBuffer((__gm__ T*)x , totalLength);
    inputGMY.SetGlobalBuffer((__gm__ T*)y , scoresLength);
    outputGMZ.SetGlobalBuffer((__gm__ uint8_t*)z , outLength);//一个box对应四个输入

    pipe.InitBuffer(inputQueueX, BUFFER_NUM, totalLength * sizeof(T));
    pipe.InitBuffer(inputQueueY, BUFFER_NUM, scoresLength * sizeof(T));
    pipe.InitBuffer(outputQueueZ, BUFFER_NUM, outLength * sizeof(uint8_t));

    pipe.InitBuffer(tmpBuffer, outLength * sizeof(uint8_t));
}

template <typename T>
__aicore__ inline void NMSWithMask<T>::CopyIn()
{
    AscendC::LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    AscendC::LocalTensor<T> yLocal = inputQueueY.AllocTensor<T>();
    AscendC::DataCopy(xLocal, inputGMX[0], totalLength);
    AscendC::DataCopy(yLocal, inputGMY[0], scoresLength);
    inputQueueX.EnQue(xLocal);
    inputQueueY.EnQue(yLocal);
}

template <typename T>
__aicore__ inline void NMSWithMask<T>::CopyOut()
{
    AscendC::LocalTensor<uint8_t> zLocal = outputQueueZ.DeQue<uint8_t>();
    AscendC::DataCopy(outputGMZ[0], zLocal, static_cast<uint32_t>(outLength));
    outputQueueZ.FreeTensor(zLocal);
}

template <typename T>
__aicore__ inline void NMSWithMask<T>::Compute()
{
    AscendC::LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    AscendC::LocalTensor<T> yLocal = inputQueueY.DeQue<T>();
    AscendC::LocalTensor<uint8_t> zLocal = outputQueueZ.AllocTensor<uint8_t>();
    AscendC::LocalTensor<uint8_t> tmpLocal = tmpBuffer.Get<uint8_t>();//表示是否保留该框的标记，1表示保留，0表示不保留
    
    for(uint32_t i = 0 ; i < (rawLength / 4) ; i++){
            tmpLocal.SetValue(i, 1); // Initially marked as retain
            zLocal.SetValue(i, 0); // Initialize output mask to 0
    }
    for(uint32_t i = 0 ; i < (rawLength / 4) ; i++){
        if(tmpLocal.GetValue(i) == 0){
                continue; //该框已被标记为不保留，跳过
        }
        if(yLocal.GetValue(i) < scores_threshold){
            tmpLocal.SetValue(i, 0);
            continue;//低于置信度阈值，跳过
        }
        zLocal.SetValue(i, 1); //标记为保留
        T x1_a = xLocal.GetValue(i * 4 + 0);
        T y1_a = xLocal.GetValue(i * 4 + 1);
        T x2_a = xLocal.GetValue(i * 4 + 2);
        T y2_a = xLocal.GetValue(i * 4 + 3);
        T area1 = (x2_a - x1_a) * (y2_a - y1_a);
        for(uint32_t j = i + 1 ; j < (rawLength / 4) ; j++){
            if(tmpLocal.GetValue(j) == 0){
                continue; //该框已被标记为不保留，跳过
            }
            if(yLocal.GetValue(j) < scores_threshold){
                tmpLocal.SetValue(i, 0);
                continue;//低于置信度阈值，跳过
            }
            T x1_b = xLocal.GetValue(j * 4 + 0);
            T y1_b = xLocal.GetValue(j * 4 + 1);
            T x2_b = xLocal.GetValue(j * 4 + 2);
            T y2_b = xLocal.GetValue(j * 4 + 3);
            T area2 = (x2_b - x1_b) * (y2_b - y1_b);

            //计算交集坐标
            T x_inter_l = x1_a > x1_b ? x1_a : x1_b;
            T y_inter_l = y1_a > y1_b ? y1_a : y1_b;
            T x_inter_r = x2_a < x2_b ? x2_a : x2_b;
            T y_inter_r = y2_a < y2_b ? y2_a : y2_b;
            
            //计算交集面积
            T w = 0 > (x_inter_r  - x_inter_l) ? 0 :(x_inter_r  - x_inter_l) ;
            T h = 0 > (y_inter_r  - y_inter_l) ? 0 :(y_inter_r  - y_inter_l) ;
            T inter = w * h;

            //计算IOU
            T ovr = inter / (area1 + area2 - inter);
            if(ovr > this->iou_threshold){
                tmpLocal.SetValue(j, 0); // Mark as discarded
            }
        }
    }

    outputQueueZ.EnQue<uint8_t>(zLocal);
    inputQueueX.FreeTensor(xLocal);
    inputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void NMSWithMask<T>::Process()
{
    CopyIn();
    Compute();
    CopyOut();
}

} // namespace NsNMSWithMask
#endif // NMS_WITH_MASK_H