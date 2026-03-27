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
    template <uint32_t schMode = 0>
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
    __aicore__ inline void ProcessScalarBuildFast(int32_t innerDimAligned, int32_t bufElems);
    __aicore__ inline void ProcessBuildOnceAmplify(int32_t innerDimAligned, int32_t bufElems);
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
template <uint32_t schMode>
__aicore__ inline void TileOpImpl<T>::Process()
{
    if (myStartRow >= myEndRow) { return; }
    int32_t innerDimAligned = ((innerDim + alignElems - 1) / alignElems) * alignElems;

    if constexpr (schMode == 1) {
        int32_t bufElems = bufferBytes / elemBytes;
        ProcessScalarBuildFast(innerDimAligned, bufElems);
        return;
    }

    if constexpr (schMode == 2) {
        int32_t bufElems = bufferBytes / elemBytes;
        ProcessBuildOnceAmplify(innerDimAligned, bufElems);
        return;
    }

    int32_t outputDimAligned = ((outputInnerDim + alignElems - 1) / alignElems) * alignElems;
    int32_t inputBytes = innerDim * elemBytes;
    int32_t outputBytes = outputInnerDim * elemBytes;
    int32_t bufElems = bufferBytes / elemBytes;
    bool isInnerAligned = (innerDim == innerDimAligned);
    bool isOutputAligned = (outputInnerDim == outputDimAligned);

    int32_t inputAligned = ((totalInputElems + alignElems - 1) / alignElems) * alignElems;
    int32_t seedRows = totalInputElems / innerDim;
    int32_t inputUbElems = inputAligned;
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

    if (!splitByMult && !isInnerAligned && innerMult > 1 && outputDimAligned <= bufElems && innerDim > 12) {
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
    } else if (!isInnerAligned && innerMult > 1 && innerDim <= 12 && outputInnerDim <= bufElems) {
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
        if (!canDouble && innerDim <= 12 && totalElems <= bufElems) {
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
                T sv[12];
                for (int32_t e = 0; e < innerDim; e++) { sv[e] = inData.GetValue(e); }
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
    int32_t repeatPeriod = tilingRepeatPeriod;
    int32_t repeatInputPeriod = tilingRepeatInputPeriod;
    bool hasRepeat = (repeatPeriod > repeatInputPeriod && repeatInputPeriod > 0);
    int32_t numAmplify = hasRepeat ? (repeatPeriod / repeatInputPeriod) : 1;
    bool useAmplify = hasRepeat && (numAmplify * innerMult <= 100);

    int32_t outer = myStartRow;
    while (outer < myEndRow) {
        int32_t posInBlock = hasRepeat ? (outer % repeatPeriod) : 0;
        int32_t blockBase = hasRepeat ? (outer - posInBlock) : outer;

        bool isAmplified = useAmplify && (posInBlock >= repeatInputPeriod)
            && (blockBase >= myStartRow);
        if (isAmplified) {
            int32_t blockEnd = blockBase + repeatPeriod;
            if (blockEnd > myEndRow) { blockEnd = myEndRow; }
            outer = blockEnd;
            continue;
        }

        bool isRepeat = hasRepeat && (posInBlock >= repeatInputPeriod)
            && outer >= myStartRow + repeatInputPeriod;

        int32_t batchSize = myEndRow - outer;
        if (batchSize > maxBatch) { batchSize = maxBatch; }

        if (isRepeat) {
            int32_t srcRow = outer - repeatInputPeriod;
            int32_t repeatSrcGm = srcRow * outputInnerDim;
            if (batchSize > repeatInputPeriod) { batchSize = repeatInputPeriod; }
            int32_t remainInPeriod = repeatPeriod - posInBlock;
            if (batchSize > remainInPeriod) { batchSize = remainInPeriod; }
            int32_t dstGm = outer * outputInnerDim;
            int32_t copyElems = batchSize * outputInnerDim;
            int32_t bufElemsLocal = bufferBytes / elemBytes;
            LocalTensor<T> cpBuf = inQue.AllocTensor<T>();
            int32_t copied = 0;
            while (copied < copyElems) {
                int32_t chunk = copyElems - copied;
                if (chunk > bufElemsLocal) { chunk = (bufElemsLocal / alignElems) * alignElems; }
                int32_t chunkAligned = ((chunk + alignElems - 1) / alignElems) * alignElems;
                int32_t chunkBytes = chunk * elemBytes;
                int32_t srcByteAddr = (repeatSrcGm + copied) * elemBytes;
                if (srcByteAddr % DATA_BLOCK_BYTES == 0) {
                    DataCopy(cpBuf, gmOut[repeatSrcGm + copied], chunkAligned);
                } else {
                    DataCopyExtParams rp{1, static_cast<uint32_t>(chunkBytes), 0, 0, 0};
                    DataCopyPadExtParams<T> pp{false, 0, 0, 0};
                    DataCopyPad(cpBuf, gmOut[repeatSrcGm + copied], rp, pp);
                }
                event_t rdId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_MTE3));
                SetFlag<HardEvent::MTE2_MTE3>(rdId);
                WaitFlag<HardEvent::MTE2_MTE3>(rdId);
                DataCopyExtParams wpx{1, static_cast<uint32_t>(chunkBytes), 0, 0, 0};
                DataCopyPad(gmOut[dstGm + copied], cpBuf, wpx);
                event_t wrId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));
                SetFlag<HardEvent::MTE3_MTE2>(wrId);
                WaitFlag<HardEvent::MTE3_MTE2>(wrId);
                copied += chunk;
            }
            inQue.FreeTensor(cpBuf);
            outer += batchSize;
            continue;
        }

        if (useAmplify) {
            int32_t seedEnd = blockBase + repeatInputPeriod;
            if (seedEnd > outer && outer + batchSize > seedEnd) { batchSize = seedEnd - outer; }
            else if (seedEnd <= outer) {
                int32_t periodEndA = blockBase + repeatPeriod;
                if (outer + batchSize > periodEndA) { batchSize = periodEndA - outer; }
            }
        }
        if (batchSize < 1) { batchSize = 1; }

        LocalTensor<T> inBuf = inQue.AllocTensor<T>();
        bool canBulkRead = isInnerAligned && (batchSize > 1)
            && (SrcOff(outer + 1) - SrcOff(outer) == innerDim)
            && (SrcOff(outer + batchSize - 1) == SrcOff(outer) + (batchSize - 1) * innerDim);
        if (canBulkRead) {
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
            DataCopy(outBuf[bIdx * innerDimAligned], inData[bIdx * innerDimAligned], innerDimAligned);
        }
        inQue.FreeTensor(inData);
        outQue.EnQue(outBuf);
        LocalTensor<T> outData = outQue.DeQue<T>();

        int32_t amplifyCount = useAmplify ? numAmplify : 1;
        int32_t periodEnd = useAmplify ? (blockBase + repeatPeriod) : (myEndRow + 1);
        for (int32_t p = 0; p < amplifyCount; p++) {
            int32_t destRow = useAmplify ? (blockBase + p * repeatInputPeriod + posInBlock) : outer;
            if (destRow >= periodEnd) { break; }
            if (destRow >= myEndRow) { break; }
            int32_t writeRows = batchSize;
            if (destRow + writeRows > myEndRow) { writeRows = myEndRow - destRow; }
            if (destRow + writeRows > periodEnd) { writeRows = periodEnd - destRow; }
            if (writeRows <= 0) { break; }

            if (isInnerAligned) {
                for (int32_t bIdx = 0; bIdx < writeRows; bIdx++) {
                    int32_t dst = (destRow + bIdx) * outputInnerDim;
                    for (int32_t mIdx = 0; mIdx < innerMult; mIdx++) {
                        DataCopy(gmOut[dst + mIdx * innerDim], outData[bIdx * innerDimAligned], innerDim);
                    }
                }
            } else {
                DataCopyExtParams writeParams{1, static_cast<uint32_t>(inputBytes), 0, 0, 0};
                for (int32_t bIdx = 0; bIdx < writeRows; bIdx++) {
                    int32_t dst = (destRow + bIdx) * outputInnerDim;
                    for (int32_t mIdx = 0; mIdx < innerMult; mIdx++) {
                        DataCopyPad(gmOut[dst + mIdx * innerDim], outData[bIdx * innerDimAligned], writeParams);
                    }
                }
            }
        }

        WaitMTE3();
        outQue.FreeTensor(outData);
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

    int32_t numAmplify = hasRepeat ? (repeatPeriod / repeatInputPeriod) : 1;

    int32_t outer = myStartRow;
    while (outer < myEndRow) {
        int32_t posInBlock = hasRepeat ? (outer % repeatPeriod) : 0;
        int32_t blockBase = hasRepeat ? (outer - posInBlock) : outer;

        bool isAmplified = hasRepeat && (posInBlock >= repeatInputPeriod)
            && (blockBase >= myStartRow);

        if (isAmplified) {
            int32_t blockEnd = blockBase + repeatPeriod;
            if (blockEnd > myEndRow) { blockEnd = myEndRow; }
            outer = blockEnd;
            continue;
        }

        bool isFallbackRepeat = hasRepeat && (posInBlock >= repeatInputPeriod)
            && outer >= myStartRow + repeatInputPeriod;
        int32_t batchSize = myEndRow - outer;
        if (batchSize > maxBatch) { batchSize = maxBatch; }

        if (isFallbackRepeat) {
            int32_t srcRow = outer - repeatInputPeriod;
            int32_t repeatSrcGm = srcRow * outputInnerDim;
            if (batchSize > repeatInputPeriod) { batchSize = repeatInputPeriod; }
            int32_t remainInPeriod = repeatPeriod - posInBlock;
            if (batchSize > remainInPeriod) { batchSize = remainInPeriod; }
            int32_t dstGm = outer * outputInnerDim;
            int32_t copyElems = batchSize * outputInnerDim;
            int32_t bufElemsLocal = bufferBytes / elemBytes;
            LocalTensor<T> cpBuf = inQue.AllocTensor<T>();
            int32_t copied = 0;
            while (copied < copyElems) {
                int32_t chunk = copyElems - copied;
                if (chunk > bufElemsLocal) { chunk = (bufElemsLocal / alignElems) * alignElems; }
                int32_t chunkAligned = ((chunk + alignElems - 1) / alignElems) * alignElems;
                int32_t chunkBytes = chunk * elemBytes;
                int32_t srcByteAddr = (repeatSrcGm + copied) * elemBytes;
                if (srcByteAddr % DATA_BLOCK_BYTES == 0) {
                    DataCopy(cpBuf, gmOut[repeatSrcGm + copied], chunkAligned);
                } else {
                    DataCopyExtParams rp{1, static_cast<uint32_t>(chunkBytes), 0, 0, 0};
                    DataCopyPadExtParams<T> pp{false, 0, 0, 0};
                    DataCopyPad(cpBuf, gmOut[repeatSrcGm + copied], rp, pp);
                }
                event_t rdId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_MTE3));
                SetFlag<HardEvent::MTE2_MTE3>(rdId);
                WaitFlag<HardEvent::MTE2_MTE3>(rdId);
                DataCopyExtParams wpx{1, static_cast<uint32_t>(chunkBytes), 0, 0, 0};
                DataCopyPad(gmOut[dstGm + copied], cpBuf, wpx);
                event_t wrId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));
                SetFlag<HardEvent::MTE3_MTE2>(wrId);
                WaitFlag<HardEvent::MTE3_MTE2>(wrId);
                copied += chunk;
            }
            inQue.FreeTensor(cpBuf);
            outer += batchSize;
            continue;
        }

        if (hasRepeat) {
            int32_t seedEnd = blockBase + repeatInputPeriod;
            if (seedEnd > outer && outer + batchSize > seedEnd) { batchSize = seedEnd - outer; }
            else if (seedEnd <= outer) {
                int32_t periodEndH = blockBase + repeatPeriod;
                if (outer + batchSize > periodEndH) { batchSize = periodEndH - outer; }
            }
        }
        if (batchSize < 1) { batchSize = 1; }

        LocalTensor<T> inBuf = inQue.AllocTensor<T>();
        bool canBulkRead = (batchSize <= 1)
            || (SrcOff(outer + 1) - SrcOff(outer) == innerDim
                && SrcOff(outer + batchSize - 1) == SrcOff(outer) + (batchSize - 1) * innerDim);
        if (canBulkRead && batchSize > 1) {
            int32_t bulkSrc = SrcOff(outer);
            int32_t bulkLen = (batchSize - 1) * innerDim + innerDimAligned;
            int32_t bulkAligned = ((bulkLen + alignElems - 1) / alignElems) * alignElems;
            DataCopy(inBuf, gmIn[bulkSrc], bulkAligned);
        } else {
            for (int32_t bIdx = 0; bIdx < batchSize; bIdx++) {
                DataCopy(inBuf[bIdx * innerDimAligned], gmIn[SrcOff(outer + bIdx)], innerDimAligned);
            }
        }
        inQue.EnQue(inBuf);
        LocalTensor<T> inData = inQue.DeQue<T>();

        int32_t srcStride = canBulkRead ? innerDim : innerDimAligned;
        LocalTensor<T> outBuf = outQue.AllocTensor<T>();
        for (int32_t bIdx = 0; bIdx < batchSize; bIdx++) {
            int32_t srcBase = bIdx * srcStride;
            int32_t dstBase = bIdx * outputInnerDim;
            if (innerDim <= 3) {
                T cv0 = inData.GetValue(srcBase);
                T cv1 = (innerDim > 1) ? inData.GetValue(srcBase + 1) : cv0;
                T cv2 = (innerDim > 2) ? inData.GetValue(srcBase + 2) : cv0;
                int32_t dstOff = dstBase;
                for (int32_t mIdx = 0; mIdx < innerMult; mIdx++) {
                    outBuf.SetValue(dstOff, cv0);
                    if (innerDim > 1) { outBuf.SetValue(dstOff + 1, cv1); }
                    if (innerDim > 2) { outBuf.SetValue(dstOff + 2, cv2); }
                    dstOff += innerDim;
                }
            } else if (elemBytes == 2 && (innerDim % 2) == 0) {
                auto inU32 = inData.template ReinterpretCast<uint32_t>();
                auto outU32 = outBuf.template ReinterpretCast<uint32_t>();
                int32_t halfDim = innerDim / 2;
                uint32_t pk[6];
                int32_t srcH = srcBase / 2;
                for (int32_t e = 0; e < halfDim; e++) { pk[e] = inU32.GetValue(srcH + e); }
                for (int32_t mIdx = 0; mIdx < innerMult; mIdx++) {
                    int32_t d = (dstBase + mIdx * innerDim) / 2;
                    for (int32_t e = 0; e < halfDim; e++) { outU32.SetValue(d + e, pk[e]); }
                }
            } else if (elemBytes == 2 && (innerDim % 2) == 1 && (outputInnerDim % 2) == 0) {
                auto inU16 = inData.template ReinterpretCast<uint16_t>();
                auto outU32 = outBuf.template ReinterpretCast<uint32_t>();
                uint16_t raw[12];
                for (int32_t e = 0; e < innerDim; e++) { raw[e] = inU16.GetValue(srcBase + e); }
                uint32_t pat[12];
                for (int32_t i = 0; i < innerDim; i++) {
                    pat[i] = raw[(2 * i) % innerDim] | (static_cast<uint32_t>(raw[(2 * i + 1) % innerDim]) << 16);
                }
                int32_t totalU32 = (innerDim * innerMult) / 2;
                int32_t dstH = dstBase / 2;
                int32_t reps = totalU32 / innerDim;
                int32_t rem = totalU32 % innerDim;
                int32_t pos = dstH;
                for (int32_t r = 0; r < reps; r++) {
                    for (int32_t i = 0; i < innerDim; i++) { outU32.SetValue(pos + i, pat[i]); }
                    pos += innerDim;
                }
                for (int32_t i = 0; i < rem; i++) { outU32.SetValue(pos + i, pat[i]); }
            } else if (elemBytes == 1 && innerDim >= 4 && (innerDim % 4) == 0) {
                auto inU32 = inData.template ReinterpretCast<uint32_t>();
                auto outU32 = outBuf.template ReinterpretCast<uint32_t>();
                int32_t quartDim = innerDim / 4;
                uint32_t pk[3];
                int32_t srcQ = srcBase / 4;
                for (int32_t e = 0; e < quartDim; e++) { pk[e] = inU32.GetValue(srcQ + e); }
                for (int32_t mIdx = 0; mIdx < innerMult; mIdx++) {
                    int32_t d = (dstBase + mIdx * innerDim) / 4;
                    for (int32_t e = 0; e < quartDim; e++) { outU32.SetValue(d + e, pk[e]); }
                }
            } else {
                T cached[12];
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
        int32_t totalOutBytes = totalOutElems * elemBytes;
        int32_t totalOutAligned = ((totalOutElems + alignElems - 1) / alignElems) * alignElems;
        int32_t periodEnd = hasRepeat ? (blockBase + repeatPeriod) : (myEndRow + 1);
        for (int32_t p = 0; p < numAmplify; p++) {
            int32_t destRow = blockBase + p * repeatInputPeriod + posInBlock;
            if (destRow >= periodEnd) { break; }
            if (destRow >= myEndRow) { break; }
            int32_t writeRows = batchSize;
            if (destRow + writeRows > myEndRow) { writeRows = myEndRow - destRow; }
            if (writeRows <= 0) { break; }
            int32_t writeElems = writeRows * outputInnerDim;
            int32_t writeBytes = writeElems * elemBytes;
            if (writeBytes == totalOutBytes && totalOutElems == totalOutAligned) {
                DataCopy(gmOut[destRow * outputInnerDim], outData, totalOutElems);
            } else {
                DataCopyExtParams wp{1, static_cast<uint32_t>(writeBytes), 0, 0, 0};
                DataCopyPad(gmOut[destRow * outputInnerDim], outData, wp);
            }
        }

        WaitMTE3();
        outQue.FreeTensor(outData);
        outer += batchSize;
    }
}



template <typename T>
__aicore__ inline void TileOpImpl<T>::ProcessBuildOnceAmplify(int32_t innerDimAligned, int32_t bufElems)
{
    int32_t repeatPeriod = tilingRepeatPeriod;
    int32_t repeatInputPeriod = tilingRepeatInputPeriod;
    int32_t numAmplify = repeatPeriod / repeatInputPeriod;
    int32_t seedOutElems = repeatInputPeriod * outputInnerDim;
    int32_t seedOutBytes = seedOutElems * elemBytes;
    int32_t seedOutAligned = ((seedOutElems + alignElems - 1) / alignElems) * alignElems;
    int32_t seedInElems = (repeatInputPeriod - 1) * innerDim + innerDimAligned;
    int32_t firstFullPeriod = ((myStartRow + repeatPeriod - 1) / repeatPeriod) * repeatPeriod;
    int32_t lastFullPeriodEnd = (myEndRow / repeatPeriod) * repeatPeriod;
    bool seedBulkOk = (repeatInputPeriod <= 1)
        || (SrcOff(1) - SrcOff(0) == innerDim
            && SrcOff(repeatInputPeriod - 1) == SrcOff(0) + (repeatInputPeriod - 1) * innerDim);
    int32_t seedSrcStride = seedBulkOk ? innerDim : innerDimAligned;

    int32_t extStart = (myStartRow / repeatPeriod) * repeatPeriod;
    int32_t extEnd = lastFullPeriodEnd;
    if (lastFullPeriodEnd < myEndRow) {
        extEnd = lastFullPeriodEnd + repeatPeriod;
    }
    int32_t scalarFallbackStart = myStartRow;
    int32_t scalarFallbackEnd = myStartRow;

    if (extStart < extEnd) {
        int32_t curTemplateSrc = -1;
        LocalTensor<T> outData;
        bool templateBuilt = false;
        for (int32_t pb = extStart; pb < extEnd; pb += repeatPeriod) {
            int32_t periodSrc = SrcOff(pb);
            if (periodSrc != curTemplateSrc) {
                if (templateBuilt) { WaitMTE3(); outQue.FreeTensor(outData); }
                LocalTensor<T> inBuf = inQue.AllocTensor<T>();
                if (seedBulkOk) {
                    int32_t ba = ((seedInElems + alignElems - 1) / alignElems) * alignElems;
                    DataCopy(inBuf, gmIn[periodSrc], ba);
                } else {
                    for (int32_t s = 0; s < repeatInputPeriod; s++)
                        DataCopy(inBuf[s * innerDimAligned], gmIn[periodSrc + SrcOff(s)], innerDimAligned);
                }
                inQue.EnQue(inBuf);
                LocalTensor<T> inData = inQue.DeQue<T>();
                LocalTensor<T> outBuf = outQue.AllocTensor<T>();
                for (int32_t bIdx = 0; bIdx < repeatInputPeriod; bIdx++) {
                    int32_t srcBase = bIdx * seedSrcStride;
                    int32_t dstBase = bIdx * outputInnerDim;
                    if (innerDim <= 3) {
                        T cv0 = inData.GetValue(srcBase);
                        T cv1 = (innerDim > 1) ? inData.GetValue(srcBase + 1) : cv0;
                        T cv2 = (innerDim > 2) ? inData.GetValue(srcBase + 2) : cv0;
                        int32_t dOff = dstBase;
                        for (int32_t m = 0; m < innerMult; m++) {
                            outBuf.SetValue(dOff, cv0);
                            if (innerDim > 1) outBuf.SetValue(dOff + 1, cv1);
                            if (innerDim > 2) outBuf.SetValue(dOff + 2, cv2);
                            dOff += innerDim;
                        }
                    } else if (elemBytes == 2 && (innerDim % 2) == 0) {
                        auto inU32 = inData.template ReinterpretCast<uint32_t>();
                        auto outU32 = outBuf.template ReinterpretCast<uint32_t>();
                        int32_t hD = innerDim / 2;
                        uint32_t pk[6];
                        for (int32_t e = 0; e < hD; e++) pk[e] = inU32.GetValue(srcBase / 2 + e);
                        int32_t d = dstBase / 2;
                        for (int32_t m = 0; m < innerMult; m++) {
                            switch (hD) {
                            case 1: outU32.SetValue(d,pk[0]); break;
                            case 2: outU32.SetValue(d,pk[0]);outU32.SetValue(d+1,pk[1]); break;
                            case 3: outU32.SetValue(d,pk[0]);outU32.SetValue(d+1,pk[1]);outU32.SetValue(d+2,pk[2]); break;
                            case 4: outU32.SetValue(d,pk[0]);outU32.SetValue(d+1,pk[1]);outU32.SetValue(d+2,pk[2]);outU32.SetValue(d+3,pk[3]); break;
                            case 5: outU32.SetValue(d,pk[0]);outU32.SetValue(d+1,pk[1]);outU32.SetValue(d+2,pk[2]);outU32.SetValue(d+3,pk[3]);outU32.SetValue(d+4,pk[4]); break;
                            case 6: outU32.SetValue(d,pk[0]);outU32.SetValue(d+1,pk[1]);outU32.SetValue(d+2,pk[2]);outU32.SetValue(d+3,pk[3]);outU32.SetValue(d+4,pk[4]);outU32.SetValue(d+5,pk[5]); break;
                            default: for (int32_t e = 0; e < hD; e++) outU32.SetValue(d+e, pk[e]); break;
                            }
                            d += hD;
                        }
                    } else if (elemBytes == 1 && (innerDim % 4) == 0 && innerDim >= 4) {
                        auto inU32 = inData.template ReinterpretCast<uint32_t>();
                        auto outU32 = outBuf.template ReinterpretCast<uint32_t>();
                        int32_t qD = innerDim / 4;
                        uint32_t pk[3];
                        for (int32_t e = 0; e < qD; e++) pk[e] = inU32.GetValue(srcBase / 4 + e);
                        int32_t d = dstBase / 4;
                        for (int32_t m = 0; m < innerMult; m++) {
                            switch (qD) {
                            case 1: outU32.SetValue(d,pk[0]); break;
                            case 2: outU32.SetValue(d,pk[0]);outU32.SetValue(d+1,pk[1]); break;
                            case 3: outU32.SetValue(d,pk[0]);outU32.SetValue(d+1,pk[1]);outU32.SetValue(d+2,pk[2]); break;
                            default: for (int32_t e = 0; e < qD; e++) outU32.SetValue(d+e, pk[e]); break;
                            }
                            d += qD;
                        }
                    } else {
                        T cc[12];
                        for (int32_t e = 0; e < innerDim; e++) cc[e] = inData.GetValue(srcBase + e);
                        int32_t d = dstBase;
                        for (int32_t m = 0; m < innerMult; m++) {
                            switch (innerDim) {
                            case 4: outBuf.SetValue(d,cc[0]);outBuf.SetValue(d+1,cc[1]);outBuf.SetValue(d+2,cc[2]);outBuf.SetValue(d+3,cc[3]); break;
                            case 5: outBuf.SetValue(d,cc[0]);outBuf.SetValue(d+1,cc[1]);outBuf.SetValue(d+2,cc[2]);outBuf.SetValue(d+3,cc[3]);outBuf.SetValue(d+4,cc[4]); break;
                            case 6: outBuf.SetValue(d,cc[0]);outBuf.SetValue(d+1,cc[1]);outBuf.SetValue(d+2,cc[2]);outBuf.SetValue(d+3,cc[3]);outBuf.SetValue(d+4,cc[4]);outBuf.SetValue(d+5,cc[5]); break;
                            case 7: outBuf.SetValue(d,cc[0]);outBuf.SetValue(d+1,cc[1]);outBuf.SetValue(d+2,cc[2]);outBuf.SetValue(d+3,cc[3]);outBuf.SetValue(d+4,cc[4]);outBuf.SetValue(d+5,cc[5]);outBuf.SetValue(d+6,cc[6]); break;
                            case 8: outBuf.SetValue(d,cc[0]);outBuf.SetValue(d+1,cc[1]);outBuf.SetValue(d+2,cc[2]);outBuf.SetValue(d+3,cc[3]);outBuf.SetValue(d+4,cc[4]);outBuf.SetValue(d+5,cc[5]);outBuf.SetValue(d+6,cc[6]);outBuf.SetValue(d+7,cc[7]); break;
                            case 9: outBuf.SetValue(d,cc[0]);outBuf.SetValue(d+1,cc[1]);outBuf.SetValue(d+2,cc[2]);outBuf.SetValue(d+3,cc[3]);outBuf.SetValue(d+4,cc[4]);outBuf.SetValue(d+5,cc[5]);outBuf.SetValue(d+6,cc[6]);outBuf.SetValue(d+7,cc[7]);outBuf.SetValue(d+8,cc[8]); break;
                            case 10: outBuf.SetValue(d,cc[0]);outBuf.SetValue(d+1,cc[1]);outBuf.SetValue(d+2,cc[2]);outBuf.SetValue(d+3,cc[3]);outBuf.SetValue(d+4,cc[4]);outBuf.SetValue(d+5,cc[5]);outBuf.SetValue(d+6,cc[6]);outBuf.SetValue(d+7,cc[7]);outBuf.SetValue(d+8,cc[8]);outBuf.SetValue(d+9,cc[9]); break;
                            case 11: outBuf.SetValue(d,cc[0]);outBuf.SetValue(d+1,cc[1]);outBuf.SetValue(d+2,cc[2]);outBuf.SetValue(d+3,cc[3]);outBuf.SetValue(d+4,cc[4]);outBuf.SetValue(d+5,cc[5]);outBuf.SetValue(d+6,cc[6]);outBuf.SetValue(d+7,cc[7]);outBuf.SetValue(d+8,cc[8]);outBuf.SetValue(d+9,cc[9]);outBuf.SetValue(d+10,cc[10]); break;
                            case 12: outBuf.SetValue(d,cc[0]);outBuf.SetValue(d+1,cc[1]);outBuf.SetValue(d+2,cc[2]);outBuf.SetValue(d+3,cc[3]);outBuf.SetValue(d+4,cc[4]);outBuf.SetValue(d+5,cc[5]);outBuf.SetValue(d+6,cc[6]);outBuf.SetValue(d+7,cc[7]);outBuf.SetValue(d+8,cc[8]);outBuf.SetValue(d+9,cc[9]);outBuf.SetValue(d+10,cc[10]);outBuf.SetValue(d+11,cc[11]); break;
                            default: for (int32_t e = 0; e < innerDim; e++) outBuf.SetValue(d+e, cc[e]); break;
                            }
                            d += innerDim;
                        }
                    }
                }
                inQue.FreeTensor(inData);
                outQue.EnQue(outBuf);
                outData = outQue.DeQue<T>();
                curTemplateSrc = periodSrc;
                templateBuilt = true;
            }
            for (int32_t p = 0; p < numAmplify; p++) {
                int32_t destRow = pb + p * repeatInputPeriod;
                int32_t destEnd = destRow + repeatInputPeriod;
                if (destRow >= myEndRow) break;
                if (destEnd <= myStartRow) continue;
                if (destRow < myStartRow) {
                    int32_t overlapEnd = (destEnd <= myEndRow) ? destEnd : myEndRow;
                    if (overlapEnd > scalarFallbackEnd) { scalarFallbackEnd = overlapEnd; }
                    continue;
                }
                int32_t wr = (destEnd > myEndRow) ? (myEndRow - destRow) : repeatInputPeriod;
                if (wr <= 0) continue;
                if (wr == repeatInputPeriod && seedOutElems == seedOutAligned) {
                    DataCopy(gmOut[destRow * outputInnerDim], outData, seedOutElems);
                } else {
                    DataCopyExtParams wp{1, static_cast<uint32_t>(wr * outputInnerDim * elemBytes), 0, 0, 0};
                    DataCopyPad(gmOut[destRow * outputInnerDim], outData, wp);
                }
            }
            WaitMTE3();
        }
        if (templateBuilt) outQue.FreeTensor(outData);
        if (scalarFallbackStart >= scalarFallbackEnd) return;
        myStartRow = scalarFallbackStart;
        myEndRow = scalarFallbackEnd;
    }
    ProcessScalarBuildFast(innerDimAligned, bufElems);
}

template <typename T>
__aicore__ inline void TileOpImpl<T>::ProcessScalarBuildFast(int32_t innerDimAligned, int32_t bufElems)
{
    int32_t repeatPeriod = tilingRepeatPeriod;
    int32_t repeatInputPeriod = tilingRepeatInputPeriod;
    bool hasRepeat = (repeatPeriod > repeatInputPeriod && repeatInputPeriod > 0);
    int32_t numAmplify = hasRepeat ? (repeatPeriod / repeatInputPeriod) : 1;

    int32_t maxBatchIn = bufElems / innerDimAligned;
    int32_t maxBatchOut = bufElems / outputInnerDim;
    int32_t maxBatch = (maxBatchIn < maxBatchOut) ? maxBatchIn : maxBatchOut;
    if (maxBatch < 1) { maxBatch = 1; }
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
        int32_t posInBlock = hasRepeat ? (outer % repeatPeriod) : 0;
        int32_t blockBase = hasRepeat ? (outer - posInBlock) : outer;
        bool isAmplified = hasRepeat && (posInBlock >= repeatInputPeriod)
            && (blockBase >= myStartRow);
        if (isAmplified) {
            int32_t blockEnd = blockBase + repeatPeriod;
            if (blockEnd > myEndRow) { blockEnd = myEndRow; }
            outer = blockEnd;
            continue;
        }
        bool isFallbackRepeat = hasRepeat && (posInBlock >= repeatInputPeriod)
            && outer >= myStartRow + repeatInputPeriod;
        int32_t batchSize = myEndRow - outer;
        if (isFallbackRepeat) {
            int32_t srcRow = outer - repeatInputPeriod;
            int32_t repeatSrcGm = srcRow * outputInnerDim;
            if (batchSize > repeatInputPeriod) { batchSize = repeatInputPeriod; }
            int32_t remainInPeriod = repeatPeriod - posInBlock;
            if (batchSize > remainInPeriod) { batchSize = remainInPeriod; }
            int32_t dstGm = outer * outputInnerDim;
            int32_t copyElems = batchSize * outputInnerDim;
            int32_t bufElemsLocal = bufferBytes / elemBytes;
            LocalTensor<T> cpBuf = inQue.AllocTensor<T>();
            int32_t copied = 0;
            while (copied < copyElems) {
                int32_t chunk = copyElems - copied;
                if (chunk > bufElemsLocal) { chunk = (bufElemsLocal / alignElems) * alignElems; }
                int32_t chunkBytes = chunk * elemBytes;
                int32_t srcByteAddr = (repeatSrcGm + copied) * elemBytes;
                if (srcByteAddr % DATA_BLOCK_BYTES == 0) {
                    int32_t ca = ((chunk + alignElems - 1) / alignElems) * alignElems;
                    DataCopy(cpBuf, gmOut[repeatSrcGm + copied], ca);
                } else {
                    DataCopyExtParams rp{1, static_cast<uint32_t>(chunkBytes), 0, 0, 0};
                    DataCopyPadExtParams<T> pp{false, 0, 0, 0};
                    DataCopyPad(cpBuf, gmOut[repeatSrcGm + copied], rp, pp);
                }
                event_t rdId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_MTE3));
                SetFlag<HardEvent::MTE2_MTE3>(rdId);
                WaitFlag<HardEvent::MTE2_MTE3>(rdId);
                DataCopyExtParams wpx{1, static_cast<uint32_t>(chunkBytes), 0, 0, 0};
                DataCopyPad(gmOut[dstGm + copied], cpBuf, wpx);
                event_t wrId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));
                SetFlag<HardEvent::MTE3_MTE2>(wrId);
                WaitFlag<HardEvent::MTE3_MTE2>(wrId);
                copied += chunk;
            }
            inQue.FreeTensor(cpBuf);
            outer += batchSize;
            continue;
        }
        if (batchSize > maxBatch) { batchSize = maxBatch; }
        if (hasRepeat) {
            int32_t seedEnd = blockBase + repeatInputPeriod;
            if (seedEnd > outer && outer + batchSize > seedEnd) { batchSize = seedEnd - outer; }
            else if (seedEnd <= outer) {
                int32_t periodEnd = blockBase + repeatPeriod;
                if (outer + batchSize > periodEnd) { batchSize = periodEnd - outer; }
            }
        }
        if (batchSize < 1) { batchSize = 1; }
        LocalTensor<T> inBuf = inQue.AllocTensor<T>();
        bool canBulkRead = (batchSize <= 1)
            || (SrcOff(outer + 1) - SrcOff(outer) == innerDim
                && SrcOff(outer + batchSize - 1) == SrcOff(outer) + (batchSize - 1) * innerDim);
        if (canBulkRead && batchSize > 1) {
            int32_t bulkSrc = SrcOff(outer);
            int32_t bulkLen = (batchSize - 1) * innerDim + innerDimAligned;
            int32_t bulkAligned = ((bulkLen + alignElems - 1) / alignElems) * alignElems;
            DataCopy(inBuf, gmIn[bulkSrc], bulkAligned);
        } else {
            for (int32_t bIdx = 0; bIdx < batchSize; bIdx++) {
                DataCopy(inBuf[bIdx * innerDimAligned], gmIn[SrcOff(outer + bIdx)], innerDimAligned);
            }
        }
        inQue.EnQue(inBuf);
        LocalTensor<T> inData = inQue.DeQue<T>();
        int32_t srcStride = canBulkRead ? innerDim : innerDimAligned;
        LocalTensor<T> outBuf = outQue.AllocTensor<T>();
        for (int32_t bIdx = 0; bIdx < batchSize; bIdx++) {
            int32_t srcBase = bIdx * srcStride;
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
            } else if (elemBytes == 2 && (innerDim % 2) == 0) {
                auto inU32 = inData.template ReinterpretCast<uint32_t>();
                auto outU32 = outBuf.template ReinterpretCast<uint32_t>();
                int32_t hD = innerDim / 2;
                uint32_t pk[6];
                for (int32_t e = 0; e < hD; e++) { pk[e] = inU32.GetValue(srcBase / 2 + e); }
                int32_t d = dstBase / 2;
                for (int32_t mIdx = 0; mIdx < innerMult; mIdx++) {
                    switch (hD) {
                    case 1: outU32.SetValue(d,pk[0]); break;
                    case 2: outU32.SetValue(d,pk[0]);outU32.SetValue(d+1,pk[1]); break;
                    case 3: outU32.SetValue(d,pk[0]);outU32.SetValue(d+1,pk[1]);outU32.SetValue(d+2,pk[2]); break;
                    case 4: outU32.SetValue(d,pk[0]);outU32.SetValue(d+1,pk[1]);outU32.SetValue(d+2,pk[2]);outU32.SetValue(d+3,pk[3]); break;
                    case 5: outU32.SetValue(d,pk[0]);outU32.SetValue(d+1,pk[1]);outU32.SetValue(d+2,pk[2]);outU32.SetValue(d+3,pk[3]);outU32.SetValue(d+4,pk[4]); break;
                    case 6: outU32.SetValue(d,pk[0]);outU32.SetValue(d+1,pk[1]);outU32.SetValue(d+2,pk[2]);outU32.SetValue(d+3,pk[3]);outU32.SetValue(d+4,pk[4]);outU32.SetValue(d+5,pk[5]); break;
                    default: for (int32_t e = 0; e < hD; e++) { outU32.SetValue(d+e, pk[e]); } break;
                    }
                    d += hD;
                }
            } else if (elemBytes == 1 && (innerDim % 4) == 0 && innerDim >= 4) {
                auto inU32 = inData.template ReinterpretCast<uint32_t>();
                auto outU32 = outBuf.template ReinterpretCast<uint32_t>();
                int32_t qD = innerDim / 4;
                uint32_t pk[3];
                for (int32_t e = 0; e < qD; e++) { pk[e] = inU32.GetValue(srcBase / 4 + e); }
                int32_t d = dstBase / 4;
                for (int32_t mIdx = 0; mIdx < innerMult; mIdx++) {
                    switch (qD) {
                    case 1: outU32.SetValue(d,pk[0]); break;
                    case 2: outU32.SetValue(d,pk[0]);outU32.SetValue(d+1,pk[1]); break;
                    case 3: outU32.SetValue(d,pk[0]);outU32.SetValue(d+1,pk[1]);outU32.SetValue(d+2,pk[2]); break;
                    default: for (int32_t e = 0; e < qD; e++) { outU32.SetValue(d+e, pk[e]); } break;
                    }
                    d += qD;
                }
            } else {
                T cc[12];
                for (int32_t e = 0; e < innerDim; e++) { cc[e] = inData.GetValue(srcBase + e); }
                int32_t d = dstBase;
                for (int32_t mIdx = 0; mIdx < innerMult; mIdx++) {
                    switch (innerDim) {
                    case 1: outBuf.SetValue(d,cc[0]); break;
                    case 2: outBuf.SetValue(d,cc[0]);outBuf.SetValue(d+1,cc[1]); break;
                    case 3: outBuf.SetValue(d,cc[0]);outBuf.SetValue(d+1,cc[1]);outBuf.SetValue(d+2,cc[2]); break;
                    case 4: outBuf.SetValue(d,cc[0]);outBuf.SetValue(d+1,cc[1]);outBuf.SetValue(d+2,cc[2]);outBuf.SetValue(d+3,cc[3]); break;
                    case 5: outBuf.SetValue(d,cc[0]);outBuf.SetValue(d+1,cc[1]);outBuf.SetValue(d+2,cc[2]);outBuf.SetValue(d+3,cc[3]);outBuf.SetValue(d+4,cc[4]); break;
                    case 6: outBuf.SetValue(d,cc[0]);outBuf.SetValue(d+1,cc[1]);outBuf.SetValue(d+2,cc[2]);outBuf.SetValue(d+3,cc[3]);outBuf.SetValue(d+4,cc[4]);outBuf.SetValue(d+5,cc[5]); break;
                    case 7: outBuf.SetValue(d,cc[0]);outBuf.SetValue(d+1,cc[1]);outBuf.SetValue(d+2,cc[2]);outBuf.SetValue(d+3,cc[3]);outBuf.SetValue(d+4,cc[4]);outBuf.SetValue(d+5,cc[5]);outBuf.SetValue(d+6,cc[6]); break;
                    case 8: outBuf.SetValue(d,cc[0]);outBuf.SetValue(d+1,cc[1]);outBuf.SetValue(d+2,cc[2]);outBuf.SetValue(d+3,cc[3]);outBuf.SetValue(d+4,cc[4]);outBuf.SetValue(d+5,cc[5]);outBuf.SetValue(d+6,cc[6]);outBuf.SetValue(d+7,cc[7]); break;
                    case 9: outBuf.SetValue(d,cc[0]);outBuf.SetValue(d+1,cc[1]);outBuf.SetValue(d+2,cc[2]);outBuf.SetValue(d+3,cc[3]);outBuf.SetValue(d+4,cc[4]);outBuf.SetValue(d+5,cc[5]);outBuf.SetValue(d+6,cc[6]);outBuf.SetValue(d+7,cc[7]);outBuf.SetValue(d+8,cc[8]); break;
                    case 10: outBuf.SetValue(d,cc[0]);outBuf.SetValue(d+1,cc[1]);outBuf.SetValue(d+2,cc[2]);outBuf.SetValue(d+3,cc[3]);outBuf.SetValue(d+4,cc[4]);outBuf.SetValue(d+5,cc[5]);outBuf.SetValue(d+6,cc[6]);outBuf.SetValue(d+7,cc[7]);outBuf.SetValue(d+8,cc[8]);outBuf.SetValue(d+9,cc[9]); break;
                    case 11: outBuf.SetValue(d,cc[0]);outBuf.SetValue(d+1,cc[1]);outBuf.SetValue(d+2,cc[2]);outBuf.SetValue(d+3,cc[3]);outBuf.SetValue(d+4,cc[4]);outBuf.SetValue(d+5,cc[5]);outBuf.SetValue(d+6,cc[6]);outBuf.SetValue(d+7,cc[7]);outBuf.SetValue(d+8,cc[8]);outBuf.SetValue(d+9,cc[9]);outBuf.SetValue(d+10,cc[10]); break;
                    case 12: outBuf.SetValue(d,cc[0]);outBuf.SetValue(d+1,cc[1]);outBuf.SetValue(d+2,cc[2]);outBuf.SetValue(d+3,cc[3]);outBuf.SetValue(d+4,cc[4]);outBuf.SetValue(d+5,cc[5]);outBuf.SetValue(d+6,cc[6]);outBuf.SetValue(d+7,cc[7]);outBuf.SetValue(d+8,cc[8]);outBuf.SetValue(d+9,cc[9]);outBuf.SetValue(d+10,cc[10]);outBuf.SetValue(d+11,cc[11]); break;
                    default: for (int32_t e = 0; e < innerDim; e++) { outBuf.SetValue(d+e,cc[e]); } break;
                    }
                    d += innerDim;
                }
            }
        }
        inQue.FreeTensor(inData);
        outQue.EnQue(outBuf);
        LocalTensor<T> outData = outQue.DeQue<T>();
        int32_t totalOutElems = batchSize * outputInnerDim;
        int32_t totalOutBytes = totalOutElems * elemBytes;
        int32_t totalOutAligned = ((totalOutElems + alignElems - 1) / alignElems) * alignElems;
        int32_t periodEnd = hasRepeat ? (blockBase + repeatPeriod) : (myEndRow + 1);
        for (int32_t p = 0; p < numAmplify; p++) {
            int32_t destRow = blockBase + p * repeatInputPeriod + posInBlock;
            if (destRow >= periodEnd) { break; }
            if (destRow >= myEndRow) { break; }
            int32_t writeRows = batchSize;
            if (destRow + writeRows > myEndRow) { writeRows = myEndRow - destRow; }
            if (writeRows <= 0) { break; }
            int32_t writeElems = writeRows * outputInnerDim;
            int32_t writeBytes = writeElems * elemBytes;
            if (writeBytes == totalOutBytes && totalOutElems == totalOutAligned) {
                DataCopy(gmOut[destRow * outputInnerDim], outData, totalOutElems);
            } else {
                DataCopyExtParams wp{1, static_cast<uint32_t>(writeBytes), 0, 0, 0};
                DataCopyPad(gmOut[destRow * outputInnerDim], outData, wp);
            }
        }
        WaitMTE3();
        outQue.FreeTensor(outData);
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

    bool useScalarFR = !innerAligned && innerMult > 1 && innerDim <= 12;
    bool useCachedFR = !innerAligned && innerMult > 1 && !useScalarFR;
    bool bulkRead = innerAligned || useScalarFR || useCachedFR;

    LocalTensor<T> inBuf = inQue.AllocTensor<T>();
    if (bulkRead) {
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
            int32_t srcUb = bulkRead ? (s * innerDim) : (s * innerDimAligned);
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
            int32_t srcOff = bulkRead ? currentSrcOff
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
                } else if (elemBytes == 2 && (innerDim % 2) == 0) {
                    auto inU32 = inData.template ReinterpretCast<uint32_t>();
                    auto outU32 = outBuf.template ReinterpretCast<uint32_t>();
                    int32_t halfDim = innerDim / 2;
                    uint32_t pk[6];
                    int32_t srcH = srcOff / 2;
                    for (int32_t e = 0; e < halfDim; e++) { pk[e] = inU32.GetValue(srcH + e); }
                    for (int32_t m = 0; m < innerMult; m++) {
                        int32_t d = (outOff + m * innerDim) / 2;
                        for (int32_t e = 0; e < halfDim; e++) { outU32.SetValue(d + e, pk[e]); }
                    }
                } else if (elemBytes == 2 && (innerDim % 2) == 1 && (outputInnerDim % 2) == 0) {
                    auto inU16 = inData.template ReinterpretCast<uint16_t>();
                    auto outU32 = outBuf.template ReinterpretCast<uint32_t>();
                    uint16_t raw[12];
                    for (int32_t e = 0; e < innerDim; e++) { raw[e] = inU16.GetValue(srcOff + e); }
                    uint32_t pat[12];
                    for (int32_t i = 0; i < innerDim; i++) {
                        pat[i] = raw[(2*i) % innerDim] | (static_cast<uint32_t>(raw[(2*i+1) % innerDim]) << 16);
                    }
                    int32_t totalU32 = (innerDim * innerMult) / 2;
                    int32_t dH = outOff / 2;
                    int32_t reps = totalU32 / innerDim;
                    int32_t rem = totalU32 % innerDim;
                    int32_t pos = dH;
                    for (int32_t r = 0; r < reps; r++) {
                        for (int32_t i = 0; i < innerDim; i++) { outU32.SetValue(pos + i, pat[i]); }
                        pos += innerDim;
                    }
                    for (int32_t i = 0; i < rem; i++) { outU32.SetValue(pos + i, pat[i]); }
                } else if (elemBytes == 1 && innerDim >= 4 && (innerDim % 4) == 0) {
                    auto inU32 = inData.template ReinterpretCast<uint32_t>();
                    auto outU32 = outBuf.template ReinterpretCast<uint32_t>();
                    int32_t quartDim = innerDim / 4;
                    uint32_t pk[3];
                    int32_t srcQ = srcOff / 4;
                    for (int32_t e = 0; e < quartDim; e++) { pk[e] = inU32.GetValue(srcQ + e); }
                    for (int32_t m = 0; m < innerMult; m++) {
                        int32_t d = (outOff + m * innerDim) / 4;
                        for (int32_t e = 0; e < quartDim; e++) { outU32.SetValue(d + e, pk[e]); }
                    }
                } else {
                    T fc[12];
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
