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
 * \file tile.h
 * \brief
 */
#ifndef TILE_H
#define TILE_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "tile_tiling_data.h"
#include "tile_tiling_key.h"

#ifndef COMPLEX64_TYPE_DEFINED
#define COMPLEX64_TYPE_DEFINED
using complex64 = uint64_t;
#endif

namespace TileKernel {

using namespace AscendC;

constexpr int32_t MAX_DIM = 8;
constexpr int32_t DEFAULT_BUFFER_BYTES = 32 * 1024;
constexpr int32_t DATA_BLOCK_BYTES = 32;

template <typename T>
class TileOpImpl {
public:
    __aicore__ inline TileOpImpl() {}

    __aicore__ inline void Init(GM_ADDR inputGm, GM_ADDR outputGm, const TileTilingData* tilingPtr);
    __aicore__ inline void Process();

private:
    __aicore__ inline void ProcessSplitMult(int32_t innerDimAligned, int32_t bufElems,
                                             bool isInnerAligned, int32_t inputBytes);
    __aicore__ inline void ProcessDoubling(int32_t innerDimAligned, int32_t bufElems);
    __aicore__ inline void ProcessBuild(int32_t maxBatch, int32_t innerDimAligned, int32_t outputDimAligned,
                                         bool isOutputAligned, int32_t outputBytes);
    __aicore__ inline void ProcessPerRow(int32_t maxBatch, int32_t innerDimAligned,
                                         bool isInnerAligned, int32_t inputBytes);
    __aicore__ inline void ProcessLargeInner(int32_t bufElems);
    __aicore__ inline void ProcessScalarBuild(int32_t innerDimAligned, int32_t bufElems);
    __aicore__ inline int32_t SrcOff(int32_t outerIdx);
    __aicore__ inline void ProcessFlatResident();
    __aicore__ inline void ProcessChunkedFlatResident();

    __aicore__ inline void WaitMTE3();

    GlobalTensor<T> gmIn, gmOut;
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> inQue;
    TQue<QuePosition::VECOUT, 1> outQue;
    int32_t numDims, inputShape[MAX_DIM], multiples[MAX_DIM], outputShape[MAX_DIM];
    int32_t inputStrides[MAX_DIM], outputStrides[MAX_DIM];
    int32_t totalOutputElems, totalInputElems, elemBytes, alignElems;
    int32_t innerDim, innerMult, outputInnerDim, outerCount;
    int32_t myStartRow, myEndRow, myStartMult, myEndMult;
    bool splitByMult;
    int32_t blockDimVal;
    int32_t bufferBytes;
    int32_t tilingRepeatPeriod, tilingRepeatInputPeriod;
};

template <typename T>
__aicore__ inline void TileOpImpl<T>::Init(GM_ADDR inputGm, GM_ADDR outputGm, const TileTilingData* tilingPtr)
{
    numDims = tilingPtr->numDims;
    totalOutputElems = tilingPtr->totalOutputElems;
    totalInputElems = tilingPtr->totalInputElems;
    elemBytes = tilingPtr->elemBytes;
    if (elemBytes <= 0) { elemBytes = 1; }
    blockDimVal = tilingPtr->blockDim;
    bufferBytes = tilingPtr->ubSize > 0 ? tilingPtr->ubSize : DEFAULT_BUFFER_BYTES;
    tilingRepeatPeriod = tilingPtr->repeatPeriod;
    tilingRepeatInputPeriod = tilingPtr->repeatInputPeriod;
    for (int32_t idx = 0; idx < numDims; idx++) {
        inputShape[idx] = tilingPtr->inputShape[idx];
        multiples[idx] = tilingPtr->multiples[idx];
        outputShape[idx] = tilingPtr->outputShape[idx];
        inputStrides[idx] = tilingPtr->inputStrides[idx];
        outputStrides[idx] = tilingPtr->outputStrides[idx];
    }
    innerDim = inputShape[numDims - 1];
    innerMult = multiples[numDims - 1];
    if (innerDim <= 0) { innerDim = 1; }
    if (innerMult <= 0) { innerMult = 1; }
    outputInnerDim = innerDim * innerMult;
    outerCount = totalOutputElems / outputInnerDim;
    constexpr int32_t ALIGN = DATA_BLOCK_BYTES / static_cast<int32_t>(sizeof(T));
    alignElems = ALIGN;

    int32_t coreId = GetBlockIdx();
    int32_t totalWork = outerCount * innerMult;
    int32_t innerDimAlignedInit = ((innerDim + alignElems - 1) / alignElems) * alignElems;
    int32_t bufElemsInit = bufferBytes / elemBytes;
    splitByMult = (outerCount < blockDimVal && innerMult > 1 && innerDimAlignedInit <= bufElemsInit);

    if (splitByMult) {
        int32_t workPerCore = (totalWork + blockDimVal - 1) / blockDimVal;
        int32_t startWork = coreId * workPerCore;
        int32_t endWork = startWork + workPerCore;
        if (endWork > totalWork) { endWork = totalWork; }
        if (startWork >= totalWork) {
            myStartRow = 0; myEndRow = 0; myStartMult = 0; myEndMult = 0;
        } else {
            myStartRow = startWork / innerMult;
            myStartMult = startWork % innerMult;
            myEndRow = (endWork - 1) / innerMult;
            myEndMult = (endWork - 1) % innerMult + 1;
            if (myStartRow == myEndRow) { myEndRow = myStartRow + 1; }
            else { myEndRow = myEndRow + 1; }
        }
    } else {
        int32_t rowsPerCore = (outerCount + blockDimVal - 1) / blockDimVal;
        int32_t rowBytes = outputInnerDim * elemBytes;
        if (rowBytes > 0 && rowBytes % DATA_BLOCK_BYTES != 0) {
            int32_t g = rowBytes; int32_t bv = DATA_BLOCK_BYTES;
            while (bv) { int32_t t = bv; bv = g % bv; g = t; }
            int32_t alignStep = DATA_BLOCK_BYTES / g;
            if (alignStep > 1 && rowsPerCore > alignStep) {
                rowsPerCore = ((rowsPerCore + alignStep - 1) / alignStep) * alignStep;
            }
        }
        myStartRow = coreId * rowsPerCore;
        myEndRow = myStartRow + rowsPerCore;
        if (myEndRow > outerCount) { myEndRow = outerCount; }
        if (myStartRow >= outerCount) { myStartRow = 0; myEndRow = 0; }
        myStartMult = 0;
        myEndMult = innerMult;
    }

    gmIn.SetGlobalBuffer((__gm__ T*)inputGm);
    gmOut.SetGlobalBuffer((__gm__ T*)outputGm);
    pipe.InitBuffer(inQue, 1, bufferBytes);
    pipe.InitBuffer(outQue, 1, bufferBytes);
}

template <typename T>
__aicore__ inline void TileOpImpl<T>::Process()
{
    if (myStartRow >= myEndRow) { return; }
    int32_t innerDimAligned = ((innerDim + alignElems - 1) / alignElems) * alignElems;
    int32_t outputDimAligned = ((outputInnerDim + alignElems - 1) / alignElems) * alignElems;
    int32_t inputBytes = innerDim * elemBytes;
    int32_t outputBytes = outputInnerDim * elemBytes;
    int32_t bufElems = bufferBytes / elemBytes;
    bool isInnerAligned = (innerDim == innerDimAligned);
    bool isOutputAligned = (outputInnerDim == outputDimAligned);

    int32_t inputAligned = ((totalInputElems + alignElems - 1) / alignElems) * alignElems;
    int32_t seedRows = totalInputElems / innerDim;
    int32_t inputUbElems = isInnerAligned ? inputAligned : (seedRows * innerDimAligned);
    int32_t cacheUbElems = seedRows * outputDimAligned;
    int32_t rowsPerCore = (outerCount + blockDimVal - 1) / blockDimVal;
    bool canCacheFR = !splitByMult && !isInnerAligned && innerMult > 1
        && inputUbElems <= bufElems && cacheUbElems <= bufElems
        && rowsPerCore >= seedRows * innerDim;
    if (canCacheFR) {
        ProcessFlatResident();
        return;
    }
    if (!splitByMult && inputAligned <= bufElems && outputDimAligned <= bufElems
        && totalOutputElems >= totalInputElems * 16 && totalInputElems <= 256) {
        ProcessFlatResident();
        return;
    }

    if (!splitByMult && !isInnerAligned && innerMult > 1 && outputDimAligned <= bufElems) {
        int32_t maxSeedChunkIn = bufElems / innerDimAligned;
        int32_t maxSeedChunkOut = bufElems / outputDimAligned;
        int32_t maxSeedPerChunk = (maxSeedChunkIn < maxSeedChunkOut) ? maxSeedChunkIn : maxSeedChunkOut;
        if (maxSeedPerChunk >= 1 && seedRows > 0) {
            int32_t numChunks = (seedRows + maxSeedPerChunk - 1) / maxSeedPerChunk;
            if (numChunks > 1 && innerMult > numChunks
                && seedRows * innerDim <= rowsPerCore) {
                ProcessChunkedFlatResident();
                return;
            }
        }
    }

    if (innerDimAligned > bufElems) {
        ProcessLargeInner(bufElems);
    } else if (splitByMult) {
        ProcessSplitMult(innerDimAligned, bufElems, isInnerAligned, inputBytes);
    } else if (!isInnerAligned && innerMult > 1 && innerDim <= 8 && outputInnerDim <= bufElems) {
        ProcessScalarBuild(innerDimAligned, bufElems);
    } else {
        bool useDoubling = isInnerAligned && (innerMult >= 4) && (innerDim * 2 <= bufElems);
        bool canBuild = (outputDimAligned <= bufElems) && isInnerAligned && (innerMult > 2) && !useDoubling;
        int32_t maxBatch = canBuild ? (bufElems / outputDimAligned) : (bufElems / innerDimAligned);
        if (maxBatch < 1) { maxBatch = 1; }
        if (useDoubling) { ProcessDoubling(innerDimAligned, bufElems); }
        else if (canBuild) { ProcessBuild(maxBatch, innerDimAligned, outputDimAligned, isOutputAligned, outputBytes); }
        else { ProcessPerRow(maxBatch, innerDimAligned, isInnerAligned, inputBytes); }
    }
}

template <typename T>
__aicore__ inline void TileOpImpl<T>::ProcessSplitMult(int32_t innerDimAligned, int32_t bufElems,
                                                       bool isInnerAligned, int32_t inputBytes)
{
    for (int32_t outer = myStartRow; outer < myEndRow; outer++) {
        int32_t srcOff = SrcOff(outer);
        int32_t dstBase = outer * outputInnerDim;
        int32_t multStart = (outer == myStartRow) ? myStartMult : 0;
        int32_t multEnd = (outer == myEndRow - 1) ? myEndMult : innerMult;
        int32_t multCount = multEnd - multStart;
        int32_t totalElems = multCount * innerDim;
        bool canDouble = (innerDim % alignElems == 0);
        LocalTensor<T> inBuf = inQue.AllocTensor<T>();
        DataCopy(inBuf, gmIn[srcOff], innerDimAligned);
        inQue.EnQue(inBuf);
        LocalTensor<T> inData = inQue.DeQue<T>();
        if (!canDouble && innerDim <= 8 && totalElems <= bufElems) {
            LocalTensor<T> outBuf = outQue.AllocTensor<T>();
            if (innerDim <= 3) {
                T sv0 = inData.GetValue(0);
                T sv1 = (innerDim > 1) ? inData.GetValue(1) : sv0;
                T sv2 = (innerDim > 2) ? inData.GetValue(2) : sv0;
                for (int32_t m = 0; m < multCount; m++) {
                    int32_t base = m * innerDim;
                    outBuf.SetValue(base, sv0);
                    if (innerDim > 1) { outBuf.SetValue(base + 1, sv1); }
                    if (innerDim > 2) { outBuf.SetValue(base + 2, sv2); }
                }
            } else {
                T sv[8];
                for (int32_t e = 0; e < innerDim; e++) {
                    sv[e] = inData.GetValue(e);
                }
                for (int32_t m = 0; m < multCount; m++) {
                    int32_t base = m * innerDim;
                    for (int32_t e = 0; e < innerDim; e++) {
                        outBuf.SetValue(base + e, sv[e]);
                    }
                }
            }
            inQue.FreeTensor(inData);
            outQue.EnQue(outBuf);
            LocalTensor<T> outData = outQue.DeQue<T>();
            int32_t gmOffset = dstBase + multStart * innerDim;
            int32_t totalAligned = ((totalElems + alignElems - 1) / alignElems) * alignElems;
            if (totalElems == totalAligned) {
                DataCopy(gmOut[gmOffset], outData, totalElems);
            } else {
                DataCopyExtParams wp{1, static_cast<uint32_t>(totalElems * elemBytes), 0, 0, 0};
                DataCopyPad(gmOut[gmOffset], outData, wp);
            }
            WaitMTE3();
            outQue.FreeTensor(outData);
        } else {
            LocalTensor<T> outBuf = outQue.AllocTensor<T>();
            DataCopy(outBuf, inData, innerDimAligned);
            inQue.FreeTensor(inData);
            int32_t curLen = innerDim;
            while (canDouble && curLen * 2 <= bufElems && curLen < totalElems) {
                int32_t copyAligned = ((curLen + alignElems - 1) / alignElems) * alignElems;
                DataCopy(outBuf[curLen], outBuf, copyAligned);
                curLen *= 2;
            }
            outQue.EnQue(outBuf);
            LocalTensor<T> outData = outQue.DeQue<T>();
            int32_t written = 0;
            while (written < totalElems) {
                int32_t chunk = curLen;
                if (written + chunk > totalElems) { chunk = totalElems - written; }
                int32_t chunkAligned = ((chunk + alignElems - 1) / alignElems) * alignElems;
                int32_t gmOffset = dstBase + multStart * innerDim + written;
                if (chunk == chunkAligned) {
                    DataCopy(gmOut[gmOffset], outData, chunk);
                } else {
                    DataCopyExtParams writeParams{1, static_cast<uint32_t>(chunk * elemBytes), 0, 0, 0};
                    DataCopyPad(gmOut[gmOffset], outData, writeParams);
                }
                written += chunk;
            }
            WaitMTE3();
            outQue.FreeTensor(outData);
        }
    }
}

template <typename T>
__aicore__ inline void TileOpImpl<T>::ProcessDoubling(int32_t innerDimAligned, int32_t bufElems)
{
    for (int32_t outer = myStartRow; outer < myEndRow; outer++) {
        int32_t srcOff = SrcOff(outer);
        int32_t dstBase = outer * outputInnerDim;
        LocalTensor<T> inBuf = inQue.AllocTensor<T>();
        DataCopy(inBuf, gmIn[srcOff], innerDimAligned);
        inQue.EnQue(inBuf);
        LocalTensor<T> inData = inQue.DeQue<T>();
        LocalTensor<T> outBuf = outQue.AllocTensor<T>();
        DataCopy(outBuf, inData, innerDimAligned);
        inQue.FreeTensor(inData);
        int32_t curLen = innerDim;
        while (curLen * 2 <= bufElems && curLen * 2 <= outputInnerDim) {
            int32_t copyAligned = ((curLen + alignElems - 1) / alignElems) * alignElems;
            DataCopy(outBuf[curLen], outBuf, copyAligned);
            curLen *= 2;
        }
        outQue.EnQue(outBuf);
        LocalTensor<T> outData = outQue.DeQue<T>();
        int32_t written = 0;
        while (written < outputInnerDim) {
            int32_t chunk = curLen;
            if (written + chunk > outputInnerDim) { chunk = outputInnerDim - written; }
            int32_t chunkAligned = ((chunk + alignElems - 1) / alignElems) * alignElems;
            if (chunk == chunkAligned) {
                DataCopy(gmOut[dstBase + written], outData, chunk);
            } else {
                DataCopyExtParams writeParams{1, static_cast<uint32_t>(chunk * elemBytes), 0, 0, 0};
                DataCopyPad(gmOut[dstBase + written], outData, writeParams);
            }
            written += chunk;
        }
        WaitMTE3();
        outQue.FreeTensor(outData);
    }
}

template <typename T>
__aicore__ inline void TileOpImpl<T>::ProcessBuild(int32_t maxBatch, int32_t innerDimAligned, int32_t outputDimAligned,
                                                    bool isOutputAligned, int32_t outputBytes)
{
    int32_t outer = myStartRow;
    bool canBatchRead = (innerDim == innerDimAligned) && (myEndRow - myStartRow > 1) &&
                        (SrcOff(myStartRow + 1) - SrcOff(myStartRow) == innerDim);
    while (outer < myEndRow) {
        int32_t batchSize = myEndRow - outer;
        if (batchSize > maxBatch) { batchSize = maxBatch; }
        LocalTensor<T> inBuf = inQue.AllocTensor<T>();
        if (canBatchRead && batchSize > 1) {
            DataCopy(inBuf, gmIn[SrcOff(outer)], batchSize * innerDimAligned);
        } else {
            for (int32_t bIdx = 0; bIdx < batchSize; bIdx++) {
                DataCopy(inBuf[bIdx * innerDimAligned], gmIn[SrcOff(outer + bIdx)], innerDimAligned);
            }
        }
        inQue.EnQue(inBuf);
        LocalTensor<T> inData = inQue.DeQue<T>();
        LocalTensor<T> outBuf = outQue.AllocTensor<T>();
        for (int32_t bIdx = 0; bIdx < batchSize; bIdx++) {
            for (int32_t mIdx = 0; mIdx < innerMult; mIdx++) {
                DataCopy(outBuf[bIdx * outputDimAligned + mIdx * innerDim], inData[bIdx * innerDimAligned],
                         innerDimAligned);
            }
        }
        inQue.FreeTensor(inData);
        outQue.EnQue(outBuf);
        LocalTensor<T> outData = outQue.DeQue<T>();
        if (isOutputAligned && outputDimAligned == outputInnerDim) {
            int32_t totalCopy = batchSize * outputInnerDim;
            int32_t totalAligned = ((totalCopy + alignElems - 1) / alignElems) * alignElems;
            DataCopy(gmOut[outer * outputInnerDim], outData, totalAligned);
        } else {
            for (int32_t bIdx = 0; bIdx < batchSize; bIdx++) {
                int32_t dst = (outer + bIdx) * outputInnerDim;
                if (isOutputAligned) {
                    DataCopy(gmOut[dst], outData[bIdx * outputDimAligned], outputInnerDim);
                } else {
                    DataCopyExtParams writeParams{1, static_cast<uint32_t>(outputBytes), 0, 0, 0};
                    DataCopyPad(gmOut[dst], outData[bIdx * outputDimAligned], writeParams);
                }
            }
        }
        WaitMTE3();
        outQue.FreeTensor(outData);
        outer += batchSize;
    }
}

template <typename T>
__aicore__ inline void TileOpImpl<T>::ProcessPerRow(int32_t maxBatch, int32_t innerDimAligned,
                                                     bool isInnerAligned, int32_t inputBytes)
{
    int32_t outer = myStartRow;
    while (outer < myEndRow) {
        int32_t batchSize = myEndRow - outer;
        if (batchSize > maxBatch) { batchSize = maxBatch; }

        bool isRepeat = false;
        int32_t repeatSrcGm = 0;
        int32_t curSrc = SrcOff(outer);
        bool rowAligned = (outputInnerDim % alignElems == 0);
        if (outer > 0) {
            for (int32_t dim = numDims - 2; dim < numDims - 1; dim++) {
                int32_t period = 1;
                for (int32_t dd = dim; dd < numDims - 1; dd++) { period *= outputShape[dd]; }
                int32_t inputPeriod = 1;
                for (int32_t dd = dim; dd < numDims - 1; dd++) { inputPeriod *= inputShape[dd]; }
                if (period > inputPeriod && outer >= inputPeriod) {
                    int32_t srcRow = outer - inputPeriod;
                    int32_t srcGmAddr = srcRow * outputInnerDim;
                    int32_t dstGmAddr = outer * outputInnerDim;
                    bool srcOk = (srcGmAddr * elemBytes % DATA_BLOCK_BYTES == 0);
                    bool dstOk = (dstGmAddr * elemBytes % DATA_BLOCK_BYTES == 0);
                    bool srcByteAligned = (srcGmAddr * elemBytes % DATA_BLOCK_BYTES == 0);
                    bool gmAddrOk = rowAligned || srcByteAligned;
                    if (gmAddrOk && srcRow >= myStartRow && srcRow < outer && SrcOff(srcRow) == curSrc) {
                        isRepeat = true;
                        repeatSrcGm = srcGmAddr;
                        int32_t repeatBlockSize = inputPeriod;
                        if (batchSize > repeatBlockSize) { batchSize = repeatBlockSize; }
                        int32_t innerPeriod = (dim < numDims - 2) ? (period / outputShape[dim]) : period;
                        int32_t remainInPeriod = innerPeriod - (outer % innerPeriod);
                        if (batchSize > remainInPeriod) { batchSize = remainInPeriod; }
                        if (!rowAligned) {
                            if (batchSize > 1) { batchSize--; }
                            else { isRepeat = false; }
                        }
                        break;
                    }
                }
            }
        }

        if (isRepeat) {
            int32_t dstGm = outer * outputInnerDim;
            int32_t copyElems = batchSize * outputInnerDim;
            int32_t bufElemsLocal = bufferBytes / elemBytes;
            int32_t copied = 0;
            bool srcStartAligned = (repeatSrcGm * elemBytes % DATA_BLOCK_BYTES == 0);
            if (rowAligned || srcStartAligned) {
                while (copied < copyElems) {
                    int32_t chunk = copyElems - copied;
                    if (chunk > bufElemsLocal) { chunk = (bufElemsLocal / alignElems) * alignElems; }
                    int32_t chunkAligned = ((chunk + alignElems - 1) / alignElems) * alignElems;
                    LocalTensor<T> cpIn = inQue.AllocTensor<T>();
                    DataCopy(cpIn, gmOut[repeatSrcGm + copied], chunkAligned);
                    inQue.EnQue(cpIn);
                    LocalTensor<T> cpData = inQue.DeQue<T>();
                    LocalTensor<T> cpOut = outQue.AllocTensor<T>();
                    DataCopy(cpOut, cpData, chunkAligned);
                    inQue.FreeTensor(cpData);
                    outQue.EnQue(cpOut);
                    LocalTensor<T> cpOutData = outQue.DeQue<T>();
                    DataCopyExtParams wpx{1, static_cast<uint32_t>(chunk * elemBytes), 0, 0, 0};
                    DataCopyPad(gmOut[dstGm + copied], cpOutData, wpx);
                    WaitMTE3();
                    outQue.FreeTensor(cpOutData);
                    copied += chunk;
                }
            }
        } else {
            LocalTensor<T> inBuf = inQue.AllocTensor<T>();
            for (int32_t bIdx = 0; bIdx < batchSize; bIdx++) {
                DataCopy(inBuf[bIdx * innerDimAligned], gmIn[SrcOff(outer + bIdx)], innerDimAligned);
            }
            inQue.EnQue(inBuf);
            LocalTensor<T> inData = inQue.DeQue<T>();
            LocalTensor<T> outBuf = outQue.AllocTensor<T>();
            for (int32_t bIdx = 0; bIdx < batchSize; bIdx++) {
                DataCopy(outBuf[bIdx * innerDimAligned], inData[bIdx * innerDimAligned], innerDimAligned);
            }
            inQue.FreeTensor(inData);
            outQue.EnQue(outBuf);
            LocalTensor<T> outData = outQue.DeQue<T>();
            if (isInnerAligned) {
                for (int32_t bIdx = 0; bIdx < batchSize; bIdx++) {
                    int32_t dst = (outer + bIdx) * outputInnerDim;
                    for (int32_t mIdx = 0; mIdx < innerMult; mIdx++) {
                        DataCopy(gmOut[dst + mIdx * innerDim], outData[bIdx * innerDimAligned], innerDim);
                    }
                }
            } else {
                DataCopyExtParams writeParams{1, static_cast<uint32_t>(inputBytes), 0, 0, 0};
                for (int32_t bIdx = 0; bIdx < batchSize; bIdx++) {
                    int32_t dst = (outer + bIdx) * outputInnerDim;
                    for (int32_t mIdx = 0; mIdx < innerMult; mIdx++) {
                        DataCopyPad(gmOut[dst + mIdx * innerDim], outData[bIdx * innerDimAligned], writeParams);
                    }
                }
            }
            WaitMTE3();
            outQue.FreeTensor(outData);
        }
        outer += batchSize;
    }
}

template <typename T>
__aicore__ inline void TileOpImpl<T>::ProcessScalarBuild(int32_t innerDimAligned, int32_t bufElems)
{
    int32_t maxBatchIn = bufElems / innerDimAligned;
    int32_t maxBatchOut = bufElems / outputInnerDim;
    int32_t maxBatch = (maxBatchIn < maxBatchOut) ? maxBatchIn : maxBatchOut;
    if (maxBatch < 1) { maxBatch = 1; }

    int32_t repeatPeriod = tilingRepeatPeriod;
    int32_t repeatInputPeriod = tilingRepeatInputPeriod;
    bool hasRepeat = (repeatPeriod > repeatInputPeriod && repeatInputPeriod > 0);
    int32_t rowBytes = outputInnerDim * elemBytes;
    if (hasRepeat && rowBytes > 0 && rowBytes % DATA_BLOCK_BYTES != 0) {
        bool startAligned = (myStartRow * rowBytes % DATA_BLOCK_BYTES == 0);
        if (startAligned) {
            int32_t g = rowBytes; int32_t bv = DATA_BLOCK_BYTES;
            while (bv) { int32_t t = bv; bv = g % bv; g = t; }
            int32_t alignStep = DATA_BLOCK_BYTES / g;
            if (alignStep > 1 && maxBatch >= alignStep) {
                maxBatch = (maxBatch / alignStep) * alignStep;
            }
        }
    }

    int32_t outer = myStartRow;
    while (outer < myEndRow) {
        int32_t batchSize = myEndRow - outer;
        if (batchSize > maxBatch) { batchSize = maxBatch; }

        bool isRepeat = false;
        int32_t repeatSrcGm = 0;
        if (hasRepeat && outer >= myStartRow + repeatInputPeriod
            && (outer % repeatPeriod) >= repeatInputPeriod) {
            int32_t srcRow = outer - repeatInputPeriod;
            isRepeat = true;
            repeatSrcGm = srcRow * outputInnerDim;
            if (batchSize > repeatInputPeriod) { batchSize = repeatInputPeriod; }
            int32_t remainInPeriod = repeatPeriod - (outer % repeatPeriod);
            if (batchSize > remainInPeriod) { batchSize = remainInPeriod; }
        }

        if (isRepeat) {
            int32_t dstGm = outer * outputInnerDim;
            int32_t copyElems = batchSize * outputInnerDim;
            int32_t bufElemsLocal = bufferBytes / elemBytes;
            int32_t copied = 0;
            while (copied < copyElems) {
                int32_t chunk = copyElems - copied;
                if (chunk > bufElemsLocal) { chunk = (bufElemsLocal / alignElems) * alignElems; }
                int32_t chunkAligned = ((chunk + alignElems - 1) / alignElems) * alignElems;
                int32_t chunkBytes = chunk * elemBytes;
                int32_t srcByteAddr = (repeatSrcGm + copied) * elemBytes;
                LocalTensor<T> cpIn = inQue.AllocTensor<T>();
                if (srcByteAddr % DATA_BLOCK_BYTES == 0) {
                    DataCopy(cpIn, gmOut[repeatSrcGm + copied], chunkAligned);
                } else {
                    DataCopyExtParams rp{1, static_cast<uint32_t>(chunkBytes), 0, 0, 0};
                    DataCopyPadExtParams<T> pp{false, 0, 0, 0};
                    DataCopyPad(cpIn, gmOut[repeatSrcGm + copied], rp, pp);
                }
                inQue.EnQue(cpIn);
                LocalTensor<T> cpData = inQue.DeQue<T>();
                LocalTensor<T> cpOut = outQue.AllocTensor<T>();
                DataCopy(cpOut, cpData, chunkAligned);
                inQue.FreeTensor(cpData);
                outQue.EnQue(cpOut);
                LocalTensor<T> cpOutData = outQue.DeQue<T>();
                DataCopyExtParams wpx{1, static_cast<uint32_t>(chunkBytes), 0, 0, 0};
                DataCopyPad(gmOut[dstGm + copied], cpOutData, wpx);
                WaitMTE3();
                outQue.FreeTensor(cpOutData);
                copied += chunk;
            }
        } else {
            LocalTensor<T> inBuf = inQue.AllocTensor<T>();
            for (int32_t bIdx = 0; bIdx < batchSize; bIdx++) {
                DataCopy(inBuf[bIdx * innerDimAligned], gmIn[SrcOff(outer + bIdx)], innerDimAligned);
            }
            inQue.EnQue(inBuf);
            LocalTensor<T> inData = inQue.DeQue<T>();

            LocalTensor<T> outBuf = outQue.AllocTensor<T>();
            for (int32_t bIdx = 0; bIdx < batchSize; bIdx++) {
                int32_t srcBase = bIdx * innerDimAligned;
                int32_t dstBase = bIdx * outputInnerDim;
                if (innerDim <= 3) {
                    T cv0 = inData.GetValue(srcBase);
                    T cv1 = (innerDim > 1) ? inData.GetValue(srcBase + 1) : cv0;
                    T cv2 = (innerDim > 2) ? inData.GetValue(srcBase + 2) : cv0;
                    for (int32_t mIdx = 0; mIdx < innerMult; mIdx++) {
                        int32_t dstOff = dstBase + mIdx * innerDim;
                        outBuf.SetValue(dstOff, cv0);
                        if (innerDim > 1) { outBuf.SetValue(dstOff + 1, cv1); }
                        if (innerDim > 2) { outBuf.SetValue(dstOff + 2, cv2); }
                    }
                } else {
                    T cached[8];
                    for (int32_t e = 0; e < innerDim; e++) {
                        cached[e] = inData.GetValue(srcBase + e);
                    }
                    for (int32_t mIdx = 0; mIdx < innerMult; mIdx++) {
                        int32_t dstOff = dstBase + mIdx * innerDim;
                        for (int32_t e = 0; e < innerDim; e++) {
                            outBuf.SetValue(dstOff + e, cached[e]);
                        }
                    }
                }
            }
            inQue.FreeTensor(inData);

            outQue.EnQue(outBuf);
            LocalTensor<T> outData = outQue.DeQue<T>();

            int32_t totalOutElems = batchSize * outputInnerDim;
            int32_t totalOutAligned = ((totalOutElems + alignElems - 1) / alignElems) * alignElems;
            if (totalOutElems == totalOutAligned) {
                DataCopy(gmOut[outer * outputInnerDim], outData, totalOutElems);
            } else {
                DataCopyExtParams wp{1, static_cast<uint32_t>(totalOutElems * elemBytes), 0, 0, 0};
                DataCopyPad(gmOut[outer * outputInnerDim], outData, wp);
            }

            WaitMTE3();
            outQue.FreeTensor(outData);
        }
        outer += batchSize;
    }
}



template <typename T>
__aicore__ inline void TileOpImpl<T>::WaitMTE3()
{
    event_t id = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));
    SetFlag<HardEvent::MTE3_MTE2>(id);
    WaitFlag<HardEvent::MTE3_MTE2>(id);
}

template <typename T>
__aicore__ inline int32_t TileOpImpl<T>::SrcOff(int32_t outerIdx)
{
    int32_t offset = 0;
    int32_t temp = outerIdx;
    for (int32_t dim = numDims - 2; dim >= 0; dim--) {
        int32_t outCoord = temp % outputShape[dim];
        temp /= outputShape[dim];
        offset += (outCoord % inputShape[dim]) * inputStrides[dim];
    }
    return offset;
}

template <typename T>
__aicore__ inline void TileOpImpl<T>::ProcessFlatResident()
{
    int32_t bufElems = bufferBytes / elemBytes;
    int32_t innerDimAligned = ((innerDim + alignElems - 1) / alignElems) * alignElems;
    int32_t outputDimAligned = ((outputInnerDim + alignElems - 1) / alignElems) * alignElems;
    if (outputDimAligned < 1) { outputDimAligned = alignElems; }
    int32_t inputAligned = ((totalInputElems + alignElems - 1) / alignElems) * alignElems;
    bool isOutputAligned = (outputInnerDim == outputDimAligned);
    int32_t outputBytes = outputInnerDim * elemBytes;
    bool innerAligned = (innerDim == innerDimAligned);

    LocalTensor<T> inBuf = inQue.AllocTensor<T>();
    if (innerAligned) {
        DataCopy(inBuf, gmIn[0], inputAligned);
    } else {
        int32_t seedRowCount = totalInputElems / innerDim;
        for (int32_t s = 0; s < seedRowCount; s++) {
            int32_t gmStart = s * innerDim;
            int32_t readLen = (gmStart + innerDimAligned <= totalInputElems) ? innerDimAligned
                : ((totalInputElems - gmStart + alignElems - 1) / alignElems) * alignElems;
            DataCopy(inBuf[s * innerDimAligned], gmIn[gmStart], readLen);
        }
    }
    inQue.EnQue(inBuf);
    LocalTensor<T> inData = inQue.DeQue<T>();

    bool useScalarFR = !innerAligned && innerMult > 1 && innerDim <= 8;
    bool useCachedFR = !innerAligned && innerMult > 1 && !useScalarFR;
    int32_t seedRowCountFR = totalInputElems / innerDim;

    int32_t currentSrcOff = 0;
    int32_t outCoords[MAX_DIM];
    int32_t inCoords[MAX_DIM];
    {
        int32_t temp = myStartRow;
        for (int32_t d = numDims - 2; d >= 0; d--) {
            outCoords[d] = temp % outputShape[d];
            temp /= outputShape[d];
            inCoords[d] = outCoords[d] % inputShape[d];
            currentSrcOff += inCoords[d] * inputStrides[d];
        }
    }

    if (useCachedFR) {
        int32_t cacheRowElems = outputDimAligned;
        DataCopyExtParams wpRow{1, static_cast<uint32_t>(outputBytes), 0, 0, 0};

        LocalTensor<T> outBuf = outQue.AllocTensor<T>();
        for (int32_t s = 0; s < seedRowCountFR; s++) {
            int32_t srcUb = s * innerDimAligned;
            int32_t dstUb = s * cacheRowElems;
            for (int32_t m = 0; m < innerMult; m++) {
                for (int32_t e = 0; e < innerDim; e++) {
                    outBuf.SetValue(dstUb + m * innerDim + e, inData.GetValue(srcUb + e));
                }
            }
        }
        outQue.EnQue(outBuf);
        LocalTensor<T> outData = outQue.DeQue<T>();

        for (int32_t outer = myStartRow; outer < myEndRow; outer++) {
            int32_t cacheIdx = currentSrcOff / innerDim;
            DataCopyPad(gmOut[outer * outputInnerDim], outData[cacheIdx * cacheRowElems], wpRow);

            for (int32_t d = numDims - 2; d >= 0; d--) {
                outCoords[d]++;
                if (outCoords[d] < outputShape[d]) {
                    inCoords[d]++;
                    if (inCoords[d] >= inputShape[d]) {
                        currentSrcOff -= (inputShape[d] - 1) * inputStrides[d];
                        inCoords[d] = 0;
                    } else {
                        currentSrcOff += inputStrides[d];
                    }
                    break;
                }
                currentSrcOff -= inCoords[d] * inputStrides[d];
                outCoords[d] = 0;
                inCoords[d] = 0;
            }
        }
        WaitMTE3();
        outQue.FreeTensor(outData);
        inQue.FreeTensor(inData);
        return;
    }

    int32_t effectiveRowElems = innerAligned ? outputDimAligned
        : (useScalarFR ? outputInnerDim : (innerMult * innerDimAligned));
    int32_t overrun = (innerMult > 1 && innerAligned) ? (innerDimAligned - innerDim) : 0;
    int32_t maxBatch = (bufElems - overrun) / effectiveRowElems;
    if (maxBatch < 1) { maxBatch = 1; }

    int32_t outer = myStartRow;

    while (outer < myEndRow) {
        int32_t batchSize = myEndRow - outer;
        if (batchSize > maxBatch) { batchSize = maxBatch; }

        LocalTensor<T> outBuf = outQue.AllocTensor<T>();
        for (int32_t bIdx = 0; bIdx < batchSize; bIdx++) {
            int32_t srcOff = innerAligned ? currentSrcOff
                : ((currentSrcOff / innerDim) * innerDimAligned);
            int32_t outOff = bIdx * effectiveRowElems;
            if (innerAligned) {
                DataCopy(outBuf[outOff], inData[srcOff], innerDimAligned);
                int32_t copies = 1;
                while (copies * 2 <= innerMult) {
                    int32_t cpLen = ((copies * innerDim + alignElems - 1) / alignElems) * alignElems;
                    DataCopy(outBuf[outOff + copies * innerDim], outBuf[outOff], cpLen);
                    copies *= 2;
                }
                if (copies < innerMult) {
                    int32_t remLen = (((innerMult - copies) * innerDim + alignElems - 1) / alignElems) * alignElems;
                    DataCopy(outBuf[outOff + copies * innerDim], outBuf[outOff], remLen);
                }
            } else if (useScalarFR) {
                if (innerDim <= 3) {
                    T fc0 = inData.GetValue(srcOff);
                    T fc1 = (innerDim > 1) ? inData.GetValue(srcOff + 1) : fc0;
                    T fc2 = (innerDim > 2) ? inData.GetValue(srcOff + 2) : fc0;
                    for (int32_t m = 0; m < innerMult; m++) {
                        int32_t dstOff = outOff + m * innerDim;
                        outBuf.SetValue(dstOff, fc0);
                        if (innerDim > 1) { outBuf.SetValue(dstOff + 1, fc1); }
                        if (innerDim > 2) { outBuf.SetValue(dstOff + 2, fc2); }
                    }
                } else {
                    T fc[8];
                    for (int32_t e = 0; e < innerDim; e++) {
                        fc[e] = inData.GetValue(srcOff + e);
                    }
                    for (int32_t m = 0; m < innerMult; m++) {
                        int32_t dstOff = outOff + m * innerDim;
                        for (int32_t e = 0; e < innerDim; e++) {
                            outBuf.SetValue(dstOff + e, fc[e]);
                        }
                    }
                }
            } else {
                DataCopy(outBuf[outOff], inData[srcOff], innerDimAligned);
                for (int32_t m = 1; m < innerMult; m++) {
                    DataCopy(outBuf[outOff + m * innerDimAligned], inData[srcOff], innerDimAligned);
                }
            }
            for (int32_t d = numDims - 2; d >= 0; d--) {
                outCoords[d]++;
                if (outCoords[d] < outputShape[d]) {
                    inCoords[d]++;
                    if (inCoords[d] >= inputShape[d]) {
                        currentSrcOff -= (inputShape[d] - 1) * inputStrides[d];
                        inCoords[d] = 0;
                    } else {
                        currentSrcOff += inputStrides[d];
                    }
                    break;
                }
                currentSrcOff -= inCoords[d] * inputStrides[d];
                outCoords[d] = 0;
                inCoords[d] = 0;
            }
        }

        outQue.EnQue(outBuf);
        LocalTensor<T> outData = outQue.DeQue<T>();

        if (useScalarFR) {
            int32_t totalOutElems = batchSize * outputInnerDim;
            int32_t totalOutAligned = ((totalOutElems + alignElems - 1) / alignElems) * alignElems;
            if (totalOutElems == totalOutAligned) {
                DataCopy(gmOut[outer * outputInnerDim], outData, totalOutElems);
            } else {
                DataCopyExtParams wp{1, static_cast<uint32_t>(totalOutElems * elemBytes), 0, 0, 0};
                DataCopyPad(gmOut[outer * outputInnerDim], outData, wp);
            }
        } else if (!innerAligned && innerMult > 1) {
            int32_t inputBytesLocal = innerDim * elemBytes;
            DataCopyExtParams wp{1, static_cast<uint32_t>(inputBytesLocal), 0, 0, 0};
            for (int32_t bIdx = 0; bIdx < batchSize; bIdx++) {
                int32_t gmDst = (outer + bIdx) * outputInnerDim;
                for (int32_t m = 0; m < innerMult; m++) {
                    DataCopyPad(gmOut[gmDst + m * innerDim],
                                outData[bIdx * effectiveRowElems + m * innerDimAligned], wp);
                }
            }
        } else if (isOutputAligned) {
            int32_t totalCopy = batchSize * outputInnerDim;
            int32_t totalAligned = ((totalCopy + alignElems - 1) / alignElems) * alignElems;
            DataCopy(gmOut[outer * outputInnerDim], outData, totalAligned);
        } else {
            DataCopyExtParams wp{1, static_cast<uint32_t>(outputBytes), 0, 0, 0};
            for (int32_t bIdx = 0; bIdx < batchSize; bIdx++) {
                DataCopyPad(gmOut[(outer + bIdx) * outputInnerDim],
                            outData[bIdx * effectiveRowElems], wp);
            }
        }

        WaitMTE3();
        outQue.FreeTensor(outData);
        outer += batchSize;
    }

    inQue.FreeTensor(inData);
}

template <typename T>
__aicore__ inline void TileOpImpl<T>::ProcessChunkedFlatResident()
{
    int32_t bufElems = bufferBytes / elemBytes;
    int32_t innerDimAligned = ((innerDim + alignElems - 1) / alignElems) * alignElems;
    int32_t outputDimAligned = ((outputInnerDim + alignElems - 1) / alignElems) * alignElems;
    if (outputDimAligned < 1) { outputDimAligned = alignElems; }
    int32_t outputBytes = outputInnerDim * elemBytes;
    int32_t seedRowCount = totalInputElems / innerDim;

    int32_t maxSeedChunkIn = bufElems / innerDimAligned;
    int32_t maxSeedChunkOut = bufElems / outputDimAligned;
    int32_t maxSeedPerChunk = (maxSeedChunkIn < maxSeedChunkOut) ? maxSeedChunkIn : maxSeedChunkOut;
    if (maxSeedPerChunk < 1) { maxSeedPerChunk = 1; }

    DataCopyExtParams wpRow{1, static_cast<uint32_t>(outputBytes), 0, 0, 0};

    for (int32_t seedStart = 0; seedStart < seedRowCount; seedStart += maxSeedPerChunk) {
        int32_t seedEnd = seedStart + maxSeedPerChunk;
        if (seedEnd > seedRowCount) { seedEnd = seedRowCount; }
        int32_t chunkSeedCount = seedEnd - seedStart;

        LocalTensor<T> inBuf = inQue.AllocTensor<T>();
        for (int32_t s = 0; s < chunkSeedCount; s++) {
            int32_t gmAddr = (seedStart + s) * innerDim;
            int32_t readLen = innerDimAligned;
            if (gmAddr + readLen > totalInputElems) {
                readLen = ((totalInputElems - gmAddr + alignElems - 1) / alignElems) * alignElems;
            }
            DataCopy(inBuf[s * innerDimAligned], gmIn[gmAddr], readLen);
        }
        inQue.EnQue(inBuf);
        LocalTensor<T> inData = inQue.DeQue<T>();

        LocalTensor<T> outBuf = outQue.AllocTensor<T>();
        for (int32_t s = 0; s < chunkSeedCount; s++) {
            int32_t srcUb = s * innerDimAligned;
            int32_t dstUb = s * outputDimAligned;
            for (int32_t m = 0; m < innerMult; m++) {
                for (int32_t e = 0; e < innerDim; e++) {
                    outBuf.SetValue(dstUb + m * innerDim + e, inData.GetValue(srcUb + e));
                }
            }
        }
        inQue.FreeTensor(inData);
        outQue.EnQue(outBuf);
        LocalTensor<T> outData = outQue.DeQue<T>();

        int32_t seedStrides[MAX_DIM];
        for (int32_t d = 0; d < numDims - 1; d++) {
            seedStrides[d] = inputStrides[d] / innerDim;
        }

        int32_t currentSeedIdx = 0;
        int32_t outCoords[MAX_DIM];
        int32_t inCoords[MAX_DIM];
        {
            int32_t temp = myStartRow;
            for (int32_t d = numDims - 2; d >= 0; d--) {
                outCoords[d] = temp % outputShape[d];
                temp /= outputShape[d];
                inCoords[d] = outCoords[d] % inputShape[d];
                currentSeedIdx += inCoords[d] * seedStrides[d];
            }
        }

        for (int32_t outer = myStartRow; outer < myEndRow; outer++) {
            if (currentSeedIdx >= seedStart && currentSeedIdx < seedEnd) {
                int32_t localIdx = currentSeedIdx - seedStart;
                DataCopyPad(gmOut[outer * outputInnerDim],
                            outData[localIdx * outputDimAligned], wpRow);
            }

            for (int32_t d = numDims - 2; d >= 0; d--) {
                outCoords[d]++;
                if (outCoords[d] < outputShape[d]) {
                    inCoords[d]++;
                    if (inCoords[d] >= inputShape[d]) {
                        currentSeedIdx -= (inputShape[d] - 1) * seedStrides[d];
                        inCoords[d] = 0;
                    } else {
                        currentSeedIdx += seedStrides[d];
                    }
                    break;
                }
                currentSeedIdx -= inCoords[d] * seedStrides[d];
                outCoords[d] = 0;
                inCoords[d] = 0;
            }
        }

        WaitMTE3();
        outQue.FreeTensor(outData);
    }
}

template <typename T>
__aicore__ inline void TileOpImpl<T>::ProcessLargeInner(int32_t bufElems)
{
    int32_t chunkAligned = (bufElems / alignElems) * alignElems;
    if (chunkAligned < alignElems) { chunkAligned = alignElems; }
    for (int32_t outer = myStartRow; outer < myEndRow; outer++) {
        int32_t srcOff = SrcOff(outer);
        int32_t dstBase = outer * outputInnerDim;
        int32_t copied = 0;
        while (copied < innerDim) {
            int32_t remain = innerDim - copied;
            int32_t chunk = (remain >= chunkAligned) ? chunkAligned : remain;
            int32_t copySize = ((chunk + alignElems - 1) / alignElems) * alignElems;
            LocalTensor<T> buf = inQue.AllocTensor<T>();
            DataCopy(buf, gmIn[srcOff + copied], copySize);
            inQue.EnQue(buf);
            LocalTensor<T> bufData = inQue.DeQue<T>();
            LocalTensor<T> outBuf = outQue.AllocTensor<T>();
            DataCopy(outBuf, bufData, copySize);
            inQue.FreeTensor(bufData);
            outQue.EnQue(outBuf);
            LocalTensor<T> outData = outQue.DeQue<T>();
            for (int32_t mIdx = 0; mIdx < innerMult; mIdx++) {
                int32_t dstOff = dstBase + mIdx * innerDim + copied;
                if (chunk == copySize) {
                    DataCopy(gmOut[dstOff], outData, chunk);
                } else {
                    DataCopyExtParams writeParams{1, static_cast<uint32_t>(chunk * elemBytes), 0, 0, 0};
                    DataCopyPad(gmOut[dstOff], outData, writeParams);
                }
                WaitMTE3();
            }
            outQue.FreeTensor(outData);
            copied += chunk;
        }
    }
}

} // namespace TileKernel
#endif // TILE_H
