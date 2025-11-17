/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2025 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Zhou Jianhua<@LePenseur>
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
 * \file broadcast_v2.h
 * \brief
 */
#ifndef BROADCASTV2_H
#define BROADCASTV2_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "broadcast_v2_tiling_data.h"
#include "broadcast_v2_tiling_key.h"

namespace NsBroadcastV2 {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename T>
class BroadcastV2 {
public:
    __aicore__ inline BroadcastV2(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR z, const BroadcastV2TilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int32_t progress);
    __aicore__ inline void CopyOut(int32_t progress);
    __aicore__ inline void Compute(int32_t progress);

private:
    AscendC::TPipe pipe;
    AscendC::TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    AscendC::TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueZ;
    AscendC::TBuf<QuePosition::VECCALC> tmpBuffer;
    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMZ;

    uint32_t coreDataNum;
    uint32_t tileNum;
    uint32_t tileDataNum;
    uint32_t tailDataNum;
    uint32_t processDataNum;
    // 新增: 保存形状与广播因子
    // uint32_t blockLength;
    // uint32_t tileLength;
    // uint32_t tileLength2;
    uint32_t dim;
    uint32_t tmpSize;
    uint32_t axis;
    uint32_t num;
    uint32_t bLength;
    uint32_t isReuseSource;
    uint32_t sLength;    // 新增：真实第二维长度（二维时保存列数，单维时为1）
};

template <typename T>
__aicore__ inline void BroadcastV2<T>::Init(GM_ADDR x, GM_ADDR z, const BroadcastV2TilingData* tilingData)
{
    ASSERT(AscendC::GetBlockNum() != 0 && "block dim can not be zero!");
    uint32_t coreIdx = AscendC::GetBlockIdx();

    // 先把所有广播元数据装载到成员变量
    this->dim = tilingData->dim;
    this->tmpSize = tilingData->tmpSize;
    this->axis = tilingData->axis;
    this->num = tilingData->num;
    this->bLength = tilingData->bLength;
    this->isReuseSource = tilingData->isReuseSource;
    this->sLength = (this->dim == 1) ? 1u : static_cast<uint32_t>(tilingData->sLength);

    uint32_t inGlobalBufferIndex;
    uint32_t outGlobalBufferIndex;

    if (coreIdx < tilingData->tailBlockNum) {
        this->coreDataNum = tilingData->bigCoreDataNum;
        this->tileNum = tilingData->finalBigTileNum;
        this->tailDataNum = tilingData->bigTailDataNum;
        inGlobalBufferIndex = tilingData->bigCoreDataNum * coreIdx;
        outGlobalBufferIndex = tilingData->bigCoreDataNum * this->num * coreIdx;
    } else {
        this->coreDataNum = tilingData->smallCoreDataNum;
        this->tileNum = tilingData->finalSmallTileNum;
        this->tailDataNum = tilingData->smallTailDataNum;

        inGlobalBufferIndex = tilingData->bigCoreDataNum * tilingData->tailBlockNum +
                              tilingData->smallCoreDataNum * (coreIdx - tilingData->tailBlockNum);

        uint32_t bigCoresOutputSize = tilingData->bigCoreDataNum * this->num * tilingData->tailBlockNum;
        uint32_t precedingSmallCoresOutputSize =
            tilingData->smallCoreDataNum * this->num * (coreIdx - tilingData->tailBlockNum);
        outGlobalBufferIndex = bigCoresOutputSize + precedingSmallCoresOutputSize;
    }

    this->tileDataNum = tilingData->tileDataNum;
    uint32_t outCoreDataNum = this->coreDataNum * this->num;

    inputGMX.SetGlobalBuffer((__gm__ T*)x + inGlobalBufferIndex, this->coreDataNum);
    outputGMZ.SetGlobalBuffer((__gm__ T*)z + outGlobalBufferIndex, outCoreDataNum);
    
    if (this->tileDataNum > 0) {
        pipe.InitBuffer(inputQueueX, BUFFER_NUM, this->tileDataNum * sizeof(T));
        pipe.InitBuffer(outputQueueZ, BUFFER_NUM, this->tileDataNum * this->num * sizeof(T));
    }
    
    if (this->tmpSize > 0) {
        pipe.InitBuffer(tmpBuffer, this->tmpSize);
    }
}

template <typename T>
__aicore__ inline void BroadcastV2<T>::CopyIn(int32_t progress)
{
    AscendC::LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    AscendC::DataCopy(xLocal, inputGMX[progress * this->tileDataNum], this->processDataNum);
    inputQueueX.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void BroadcastV2<T>::CopyOut(int32_t progress)
{
    AscendC::LocalTensor<T> zLocal = outputQueueZ.DeQue<T>();
    uint32_t outOffset = progress * this->tileDataNum * this->num;
    uint32_t outLength = this->processDataNum * this->num;
    AscendC::DataCopy(outputGMZ[outOffset], zLocal, outLength);
    outputQueueZ.FreeTensor(zLocal); 
}

template <typename T>
__aicore__ inline void BroadcastV2<T>::Compute(int32_t progress)
{
    AscendC::LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    AscendC::LocalTensor<T> zLocal = outputQueueZ.AllocTensor<T>();

    uint32_t sLen = this->sLength;
    // 二维时 tile 总元素保证已按行整齐，所以 rowsThisTile 可直接整除
    uint32_t rowsThisTile = (this->dim == 2 && sLen > 0) ? (this->processDataNum / sLen) : 0;
    bool hasTmp = (this->tmpSize > 0);

    // 32B 对齐要求：元素颗粒的倍数
    uint32_t alignUnitElems = 32u / sizeof(T);
    if (alignUnitElems == 0) alignUnitElems = 1;

    // 判定是否使用硬件 BroadCast
    bool useHw = false;
    if (this->dim == 1) {
        // 一维时再检查输出长度对齐，避免不对齐时硬件异常
        uint32_t outLen = this->processDataNum * this->num;
        useHw = ((this->processDataNum % alignUnitElems) == 0) &&
                ((outLen % alignUnitElems) == 0);
    } else { // dim == 2
        if (this->axis == 0) {
            // axis=0 要求源第二维 sLen 对齐；可宽松：只检 sLen
            uint32_t outRows = rowsThisTile * this->num;
            useHw = ((sLen % alignUnitElems) == 0) &&
                    ((rowsThisTile % alignUnitElems) == 0) &&
                    ((outRows % alignUnitElems) == 0);
        } else { // axis == 1
            // axis=1 要求源第一维 bLength 对齐；输出第二维 sLen*num 对齐；行数对齐
            uint32_t outCols = sLen * this->num;
            useHw = ((this->bLength % alignUnitElems) == 0) &&
                    ((rowsThisTile % alignUnitElems) == 0) &&
                    ((outCols % alignUnitElems) == 0);
        }
    }

    AscendC::LocalTensor<uint8_t> tmpLocal;
    if (useHw && hasTmp) {
        tmpLocal = tmpBuffer.Get<uint8_t>();
    }

    if (useHw) {
        if (this->dim == 1) {
            const uint32_t srcShape[] = {this->processDataNum};
            const uint32_t dstShape[] = {this->processDataNum * this->num};
            if (hasTmp) {
                AscendC::BroadCast<T, 1, 0>(zLocal, xLocal, dstShape, srcShape, tmpLocal);
            } else {
                AscendC::BroadCast<T, 1, 0>(zLocal, xLocal, dstShape, srcShape);
            }
        } else {
            const uint32_t srcShape[] = {rowsThisTile, sLen};
            if (this->axis == 0) {
                const uint32_t dstShape[] = {rowsThisTile * this->num, sLen};
                if (hasTmp) {
                    AscendC::BroadCast<T, 2, 0>(zLocal, xLocal, dstShape, srcShape, tmpLocal);
                } else {
                    AscendC::BroadCast<T, 2, 0>(zLocal, xLocal, dstShape, srcShape);
                }
            } else { // axis == 1
                const uint32_t dstShape[] = {rowsThisTile, sLen * this->num};
                if (hasTmp) {
                    AscendC::BroadCast<T, 2, 1>(zLocal, xLocal, dstShape, srcShape, tmpLocal);
                } else {
                    AscendC::BroadCast<T, 2, 1>(zLocal, xLocal, dstShape, srcShape);
                }
            }
        }
    } else {
        // 软件 fallback：全量行/段复制，不进行单元素访问
        if (this->dim == 1) {
            // 输出被视为 num 段连续，每段长度 processDataNum
            AscendC::LocalTensor<T> srcVec = xLocal[0];
            for (uint32_t k = 0; k < this->num; ++k) {
                AscendC::LocalTensor<T> dstVec = zLocal[k * this->processDataNum];
                AscendC::DataCopy(dstVec, srcVec, this->processDataNum);
            }
        } else {
            if (this->axis == 0) {
                // 扩第一维：行复制成 num 份 (rowsThisTile*num, sLen)
                for (uint32_t r = 0; r < rowsThisTile; ++r) {
                    AscendC::LocalTensor<T> inRow = xLocal[r * sLen];
                    for (uint32_t k = 0; k < this->num; ++k) {
                        // 输出行顺序：分块后 (k*rowsThisTile + r)
                        uint32_t outRowIdx = k * rowsThisTile + r;
                        AscendC::LocalTensor<T> outRow = zLocal[outRowIdx * sLen];
                        AscendC::DataCopy(outRow, inRow, sLen);
                    }
                }
            } else { // axis == 1
                // 扩第二维：同一行的 sLen 复制到 num 段 (rowsThisTile, sLen*num)
                uint32_t outRowStride = sLen * this->num;
                for (uint32_t r = 0; r < rowsThisTile; ++r) {
                    AscendC::LocalTensor<T> inRow = xLocal[r * sLen];
                    uint32_t outRowBaseElem = r * outRowStride;
                    for (uint32_t k = 0; k < this->num; ++k) {
                        AscendC::LocalTensor<T> outSeg = zLocal[outRowBaseElem + k * sLen];
                        AscendC::DataCopy(outSeg, inRow, sLen);
                    }
                }
            }
        }
    }

    if (useHw && hasTmp) {
        tmpBuffer.FreeTensor(tmpLocal);
    }

    outputQueueZ.EnQue<T>(zLocal);
    inputQueueX.FreeTensor(xLocal);
    // AscendC::LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    // AscendC::LocalTensor<T> zLocal = outputQueueZ.AllocTensor<T>();

    // uint32_t realSLength = this->sLength;      // 列数
    // uint32_t rowsThisTile = this->processDataNum / realSLength; // 当前 tile 行数

    // if (this->tmpSize > 0) {
    //     AscendC::LocalTensor<uint8_t> tmpLocal = tmpBuffer.Get<uint8_t>();
    //     if (this->dim == 1) {
    //         const uint32_t srcShape[] = {this->processDataNum};
    //         const uint32_t dstShape[] = {this->processDataNum * this->num};
    //         AscendC::BroadCast<T, 1, 0>(zLocal, xLocal, dstShape, srcShape, tmpLocal);
    //     } else {
    //         const uint32_t srcShape[] = {rowsThisTile, realSLength};
    //         if (this->axis == 0) {
    //             const uint32_t dstShape[] = {rowsThisTile * this->num, realSLength};
    //             AscendC::BroadCast<T, 2, 0>(zLocal, xLocal, dstShape, srcShape, tmpLocal);
    //         } else {
    //             const uint32_t dstShape[] = {rowsThisTile, realSLength * this->num};
    //             AscendC::BroadCast<T, 2, 1>(zLocal, xLocal, dstShape, srcShape, tmpLocal);
    //         }
    //     }
    //     tmpBuffer.FreeTensor(tmpLocal);
    // } else {
    //     if (this->dim == 1) {
    //         const uint32_t srcShape[] = {this->processDataNum};
    //         const uint32_t dstShape[] = {this->processDataNum * this->num};
    //         AscendC::BroadCast<T, 1, 0>(zLocal, xLocal, dstShape, srcShape);
    //     } else {
    //         const uint32_t srcShape[] = {rowsThisTile, realSLength};
    //         if (this->axis == 0) {
    //             const uint32_t dstShape[] = {rowsThisTile * this->num, realSLength};
    //             AscendC::BroadCast<T, 2, 0>(zLocal, xLocal, dstShape, srcShape);
    //         } else {
    //             const uint32_t dstShape[] = {rowsThisTile, realSLength * this->num};
    //             AscendC::BroadCast<T, 2, 1>(zLocal, xLocal, dstShape, srcShape);
    //         }
    //     }
    // }
    // outputQueueZ.EnQue<T>(zLocal);
    // inputQueueX.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void BroadcastV2<T>::Process()
{
    int32_t loopCount = this->tileNum;
    if (loopCount == 0) { // 如果该核没有分配到tile，直接返回
        return;
    }
    this->processDataNum = this->tileDataNum;
    for (int32_t i = 0; i < loopCount; i++) {
        if (i == this->tileNum - 1) {
            this->processDataNum = this->tailDataNum;
        }
        if (this->processDataNum == 0) { // 如果当前tile大小为0，跳过
            continue;
        }
        // 安全校验：二维必须整行
        if (this->dim == 2) {
            ASSERT((this->processDataNum % this->sLength) == 0 && "processDataNum not aligned to sLength");
        }
        CopyIn(i);
        Compute(i);
        CopyOut(i);
    }
}

} // namespace NsBroadcastV2
#endif // BROADCASTV2_H