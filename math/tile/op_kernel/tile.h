/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OP_KERNEL_TILE_H
#define OP_KERNEL_TILE_H

#include "kernel_operator.h"
using namespace AscendC;

constexpr int32_t MAX_DIM = 8;
constexpr int32_t DEFAULT_BUFFER_BYTES = 32 * 1024;
constexpr int32_t GATHER_MAX_REPEAT = 255;
constexpr int32_t GATHER_OFFSET_BYTES = 256;
constexpr int32_t SMALL_INNER_DIM_THRESHOLD = 16;
constexpr int32_t SMALL_OUTPUT_DIM_THRESHOLD = 32;
constexpr int32_t DATA_BLOCK_BYTES = 32;

struct TileTilingData {
    int32_t numDims;
    int32_t inputShape[MAX_DIM];
    int32_t multiples[MAX_DIM];
    int32_t outputShape[MAX_DIM];
    int32_t inputStrides[MAX_DIM];
    int32_t outputStrides[MAX_DIM];
    int32_t totalInputElems;
    int32_t totalOutputElems;
    int32_t elemBytes;
    int32_t blockDim;
    int32_t ubSize;
};

template <typename T>
class TileOpImpl {
public:
    __aicore__ inline TileOpImpl() {}

    __aicore__ inline void Init(GM_ADDR tilingGm, GM_ADDR inputGm, GM_ADDR outputGm)
    {
        auto tilingPtr = (__gm__ TileTilingData *)tilingGm;
        numDims = tilingPtr->numDims;
        totalOutputElems = tilingPtr->totalOutputElems;
        elemBytes = tilingPtr->elemBytes;
        if (elemBytes <= 0) { elemBytes = 1; }
        blockDimVal = tilingPtr->blockDim;
        bufferBytes = tilingPtr->ubSize > 0 ? tilingPtr->ubSize : DEFAULT_BUFFER_BYTES;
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
        splitByMult = (outerCount < blockDimVal && innerMult > 1);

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
            myStartRow = coreId * rowsPerCore;
            myEndRow = myStartRow + rowsPerCore;
            if (myEndRow > outerCount) { myEndRow = outerCount; }
            if (myStartRow >= outerCount) { myStartRow = 0; myEndRow = 0; }
            myStartMult = 0;
            myEndMult = innerMult;
        }

        gmIn.SetGlobalBuffer((__gm__ T *)inputGm);
        gmOut.SetGlobalBuffer((__gm__ T *)outputGm);
        pipe.InitBuffer(inQue, 1, bufferBytes);
        pipe.InitBuffer(outQue, 1, bufferBytes);
        pipe.InitBuffer(tmpBuf, bufferBytes);
    }

    __aicore__ inline void Process()
    {
        if (myStartRow >= myEndRow) { return; }
        int32_t innerDimAligned = ((innerDim + alignElems - 1) / alignElems) * alignElems;
        int32_t outputDimAligned = ((outputInnerDim + alignElems - 1) / alignElems) * alignElems;
        int32_t inputBytes = innerDim * elemBytes;
        int32_t outputBytes = outputInnerDim * elemBytes;
        int32_t bufElems = bufferBytes / elemBytes;
        bool isInnerAligned = (innerDim == innerDimAligned);
        bool isOutputAligned = (outputInnerDim == outputDimAligned);

        if (splitByMult) {
            ProcessSplitMult(innerDimAligned, bufElems, isInnerAligned, inputBytes);
        } else {
            bool useDoubling = isInnerAligned && (innerMult >= 4) && (innerDim * 2 <= bufElems);
            bool canBuild = (outputDimAligned <= bufElems) && isInnerAligned && (innerMult > 2) && !useDoubling;
            int32_t maxBatch = canBuild ? (bufElems / outputDimAligned) : (bufElems / innerDimAligned);
            if (maxBatch < 1) { maxBatch = 1; }
            if (useDoubling) { ProcessDoubling(innerDimAligned, bufElems); }
            else if (canBuild) { ProcessBuild(maxBatch, innerDimAligned, outputDimAligned, isOutputAligned, outputBytes); }
            else if (!isInnerAligned && innerMult > 1 && innerDim <= SMALL_INNER_DIM_THRESHOLD && outputInnerDim <= SMALL_OUTPUT_DIM_THRESHOLD && (numDims <= 2 || elemBytes >= 2)) {
                ProcessGather(innerDimAligned, bufElems);
            }
            else { ProcessPerRow(maxBatch, innerDimAligned, isInnerAligned, inputBytes); }
        }
    }

private:
    __aicore__ inline void ProcessSplitMult(int32_t innerDimAligned, int32_t bufElems,
                                             bool isInnerAligned, int32_t inputBytes)
    {
        for (int32_t outer = myStartRow; outer < myEndRow; outer++) {
            int32_t srcOff = SrcOff(outer);
            int32_t dstBase = outer * outputInnerDim;
            int32_t multStart = (outer == myStartRow) ? myStartMult : 0;
            int32_t multEnd = (outer == myEndRow - 1) ? myEndMult : innerMult;
            int32_t multCount = multEnd - multStart;
            LocalTensor<T> inBuf = inQue.AllocTensor<T>();
            DataCopy(inBuf, gmIn[srcOff], innerDimAligned);
            inQue.EnQue(inBuf);
            LocalTensor<T> inData = inQue.DeQue<T>();
            LocalTensor<T> outBuf = outQue.AllocTensor<T>();
            DataCopy(outBuf, inData, innerDimAligned);
            inQue.FreeTensor(inData);
            int32_t curLen = innerDim;
            bool canDouble = (innerDim % alignElems == 0);
            while (canDouble && curLen * 2 <= bufElems && curLen < multCount * innerDim) {
                int32_t copyAligned = ((curLen + alignElems - 1) / alignElems) * alignElems;
                DataCopy(outBuf[curLen], outBuf, copyAligned);
                curLen *= 2;
            }
            outQue.EnQue(outBuf);
            LocalTensor<T> outData = outQue.DeQue<T>();
            int32_t written = 0;
            int32_t totalElems = multCount * innerDim;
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
            pipe_barrier(PIPE_ALL);
            outQue.FreeTensor(outData);
        }
    }

    __aicore__ inline void ProcessDoubling(int32_t innerDimAligned, int32_t bufElems)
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
            pipe_barrier(PIPE_ALL);
            outQue.FreeTensor(outData);
        }
    }

    __aicore__ inline void ProcessBuild(int32_t maxBatch, int32_t innerDimAligned, int32_t outputDimAligned,
                                         bool isOutputAligned, int32_t outputBytes)
    {
        int32_t outer = myStartRow;
        while (outer < myEndRow) {
            int32_t batchSize = myEndRow - outer;
            if (batchSize > maxBatch) { batchSize = maxBatch; }
            LocalTensor<T> inBuf = inQue.AllocTensor<T>();
            for (int32_t bIdx = 0; bIdx < batchSize; bIdx++) {
                DataCopy(inBuf[bIdx * innerDimAligned], gmIn[SrcOff(outer + bIdx)], innerDimAligned);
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
            for (int32_t bIdx = 0; bIdx < batchSize; bIdx++) {
                int32_t dst = (outer + bIdx) * outputInnerDim;
                if (isOutputAligned) {
                    DataCopy(gmOut[dst], outData[bIdx * outputDimAligned], outputInnerDim);
                } else {
                    DataCopyExtParams writeParams{1, static_cast<uint32_t>(outputBytes), 0, 0, 0};
                    DataCopyPad(gmOut[dst], outData[bIdx * outputDimAligned], writeParams);
                }
            }
            pipe_barrier(PIPE_ALL);
            outQue.FreeTensor(outData);
            outer += batchSize;
        }
    }

    __aicore__ inline void ProcessGather(int32_t innerDimAligned, int32_t bufElems)
    {
        int32_t uniqueRows = (numDims >= 2) ? inputShape[numDims - 2] : 1;
        int32_t blockRepeat = (numDims >= 2) ? multiples[numDims - 2] : 1;
        int32_t rowsPerABlock = uniqueRows * blockRepeat;
        int32_t maxBatchRows = rowsPerABlock;
        int32_t inElems = ((uniqueRows * innerDim + alignElems - 1) / alignElems) * alignElems;
        int32_t outElemsMax = maxBatchRows * outputInnerDim;
        int32_t gatherLimit = GATHER_MAX_REPEAT * (GATHER_OFFSET_BYTES / static_cast<int32_t>(sizeof(T)));
        if (outElemsMax > gatherLimit) {
            maxBatchRows = gatherLimit / outputInnerDim;
            outElemsMax = maxBatchRows * outputInnerDim;
        }
        int32_t totalUB = inElems * 2 * elemBytes + outElemsMax * elemBytes + outElemsMax * 4;
        while (totalUB > bufferBytes * 4 && maxBatchRows > uniqueRows) {
            maxBatchRows /= 2;
            outElemsMax = maxBatchRows * outputInnerDim;
            totalUB = inElems * 2 * elemBytes + outElemsMax * elemBytes + outElemsMax * 4;
        }

        TBuf<QuePosition::VECCALC> offsetBuf;
        pipe.InitBuffer(offsetBuf, outElemsMax * static_cast<int32_t>(sizeof(uint32_t)));
        LocalTensor<uint32_t> offsetTable = offsetBuf.Get<uint32_t>();
        for (int32_t col = 0; col < outputInnerDim; col++) {
            offsetTable.SetValue(col, static_cast<uint32_t>((col % innerDim) * elemBytes));
        }
        int32_t rowInc = innerDim * elemBytes;
        int32_t builtRows = 1;
        while (builtRows < uniqueRows) {
            int32_t toCopy = builtRows;
            if (builtRows + toCopy > uniqueRows) { toCopy = uniqueRows - builtRows; }
            int32_t copyAligned = ((toCopy * outputInnerDim + alignElems - 1) / alignElems) * alignElems;
            DataCopy(offsetTable[builtRows * outputInnerDim], offsetTable, copyAligned);
            pipe_barrier(PIPE_V);
            auto offsetInt = offsetTable.ReinterpretCast<int32_t>();
            Adds(offsetInt[builtRows * outputInnerDim], offsetInt[builtRows * outputInnerDim],
                 static_cast<int32_t>(builtRows * rowInc), copyAligned);
            pipe_barrier(PIPE_V);
            builtRows += toCopy;
        }
        int32_t filledRows = uniqueRows;
        while (filledRows < maxBatchRows) {
            int32_t toCopy = filledRows;
            if (filledRows + toCopy > maxBatchRows) { toCopy = maxBatchRows - filledRows; }
            int32_t copyAligned = ((toCopy * outputInnerDim + alignElems - 1) / alignElems) * alignElems;
            DataCopy(offsetTable[filledRows * outputInnerDim], offsetTable, copyAligned);
            pipe_barrier(PIPE_V);
            filledRows += toCopy;
        }
        pipe_barrier(PIPE_V);

        TQue<QuePosition::VECIN, 2> dataInQue;
        TQue<QuePosition::VECOUT, 1> dataOutQue;
        pipe.InitBuffer(dataInQue, 2, inElems * elemBytes);
        pipe.InitBuffer(dataOutQue, 1, outElemsMax * elemBytes);

        int32_t totalABlocks = outerCount / rowsPerABlock;
        if (totalABlocks < 1) { totalABlocks = 1; }
        int32_t coreId = GetBlockIdx();
        int32_t blocksPerCore = (totalABlocks + blockDimVal - 1) / blockDimVal;
        int32_t aBlockStart = coreId * blocksPerCore;
        int32_t aBlockEnd = aBlockStart + blocksPerCore;
        if (aBlockEnd > totalABlocks) { aBlockEnd = totalABlocks; }
        int32_t groupStart = aBlockStart * rowsPerABlock;
        int32_t groupEnd = aBlockEnd * rowsPerABlock;
        if (groupStart >= outerCount) { return; }
        if (groupEnd > outerCount) { groupEnd = outerCount; }

        int32_t outer = groupStart;
        int32_t initBatch = groupEnd - outer;
        if (initBatch > maxBatchRows) { initBatch = maxBatchRows; }
        int32_t aIdx = (outer / rowsPerABlock) % ((numDims >= 2) ? inputShape[0] : 1);
        LocalTensor<T> firstIn = dataInQue.AllocTensor<T>();
        DataCopy(firstIn, gmIn[aIdx * ((numDims >= 2) ? inputStrides[0] : 0)], inElems);
        dataInQue.EnQue(firstIn);
        int32_t curBatch = initBatch;

        while (outer < groupEnd) {
            int32_t batchSize = curBatch;
            int32_t outElems = batchSize * outputInnerDim;
            int32_t outElemsAligned = ((outElems + alignElems - 1) / alignElems) * alignElems;
            int32_t nextOuter = outer + batchSize;
            int32_t nextBatch = 0;
            if (nextOuter < groupEnd) {
                nextBatch = groupEnd - nextOuter;
                if (nextBatch > maxBatchRows) { nextBatch = maxBatchRows; }
                int32_t nextAIdx = (nextOuter / rowsPerABlock) % ((numDims >= 2) ? inputShape[0] : 1);
                LocalTensor<T> nextIn = dataInQue.AllocTensor<T>();
                DataCopy(nextIn, gmIn[nextAIdx * ((numDims >= 2) ? inputStrides[0] : 0)], inElems);
                dataInQue.EnQue(nextIn);
            }
            LocalTensor<T> inData = dataInQue.DeQue<T>();
            LocalTensor<T> outBuf = dataOutQue.AllocTensor<T>();
            Gather(outBuf, inData, offsetTable, 0, static_cast<uint32_t>(outElems));
            dataInQue.FreeTensor(inData);
            dataOutQue.EnQue(outBuf);
            LocalTensor<T> outData = dataOutQue.DeQue<T>();
            int32_t dst = outer * outputInnerDim;
            if (outElems == outElemsAligned) {
                DataCopy(gmOut[dst], outData, outElems);
            } else {
                DataCopyExtParams writeParams{1, static_cast<uint32_t>(outElems * elemBytes), 0, 0, 0};
                DataCopyPad(gmOut[dst], outData, writeParams);
            }
            dataOutQue.FreeTensor(outData);
            outer = nextOuter;
            curBatch = nextBatch;
        }
    }

    __aicore__ inline void ProcessPerRow(int32_t maxBatch, int32_t innerDimAligned,
                                          bool isInnerAligned, int32_t inputBytes)
    {
        int32_t outputDimAligned = ((outputInnerDim + alignElems - 1) / alignElems) * alignElems;
        bool canBigWrite = (!isInnerAligned) && (outputInnerDim == outputDimAligned) &&
                           (outputInnerDim == innerDimAligned) && (innerMult > 1);
        int32_t outer = myStartRow;
        while (outer < myEndRow) {
            int32_t batchSize = myEndRow - outer;
            if (batchSize > maxBatch) { batchSize = maxBatch; }

            int32_t curSrc = SrcOff(outer);
            bool isRepeat = false;
            int32_t repeatSrcGm = 0;
            if (canBigWrite && outer > 0 && numDims >= 2) {
                for (int32_t dim = numDims - 2; dim >= 0; dim--) {
                    int32_t period = 1;
                    for (int32_t dd = dim; dd < numDims - 1; dd++) { period *= outputShape[dd]; }
                    int32_t inputPeriod = 1;
                    for (int32_t dd = dim; dd < numDims - 1; dd++) { inputPeriod *= inputShape[dd]; }
                    if (period > inputPeriod && outer >= inputPeriod) {
                        int32_t srcRow = outer % inputPeriod;
                        if (srcRow >= myStartRow && srcRow < outer && SrcOff(srcRow) == curSrc) {
                            isRepeat = true;
                            repeatSrcGm = srcRow * outputInnerDim;
                            int32_t repeatBlockSize = inputPeriod;
                            if (batchSize > repeatBlockSize) { batchSize = repeatBlockSize; }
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
                    DataCopy(gmOut[dstGm + copied], cpOutData, chunkAligned);
                    pipe_barrier(PIPE_ALL);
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
                    DataCopy(outBuf[bIdx * innerDimAligned], inData[bIdx * innerDimAligned], innerDimAligned);
                }
                inQue.FreeTensor(inData);
                outQue.EnQue(outBuf);
                LocalTensor<T> outData = outQue.DeQue<T>();
                if (canBigWrite) {
                    int32_t dstBase = outer * outputInnerDim;
                    DataCopy(gmOut[dstBase], outData, batchSize * innerDimAligned);
                    pipe_barrier(PIPE_ALL);
                    DataCopyExtParams writeParams{1, static_cast<uint32_t>(inputBytes), 0, 0, 0};
                    for (int32_t mIdx = 1; mIdx < innerMult; mIdx++) {
                        for (int32_t bIdx = 0; bIdx < batchSize; bIdx++) {
                            DataCopyPad(gmOut[dstBase + bIdx * outputInnerDim + mIdx * innerDim],
                                        outData[bIdx * innerDimAligned], writeParams);
                        }
                    }
                } else if (isInnerAligned) {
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
                pipe_barrier(PIPE_ALL);
                outQue.FreeTensor(outData);
            }
            outer += batchSize;
        }
    }

    __aicore__ inline int32_t SrcOff(int32_t outerIdx)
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

    GlobalTensor<T> gmIn, gmOut;
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> inQue;
    TQue<QuePosition::VECOUT, 1> outQue;
    TBuf<QuePosition::VECCALC> tmpBuf;
    int32_t numDims, inputShape[MAX_DIM], multiples[MAX_DIM], outputShape[MAX_DIM];
    int32_t inputStrides[MAX_DIM], outputStrides[MAX_DIM];
    int32_t totalOutputElems, elemBytes, alignElems;
    int32_t innerDim, innerMult, outputInnerDim, outerCount;
    int32_t myStartRow, myEndRow, myStartMult, myEndMult;
    bool splitByMult;
    int32_t blockDimVal;
    int32_t bufferBytes;
};

#endif // OP_KERNEL_TILE_H
