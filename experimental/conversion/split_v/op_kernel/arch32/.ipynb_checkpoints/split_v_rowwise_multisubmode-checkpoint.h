#include "split_v_kernel_common.h"

template<typename T>
class SplitVRowwiseMultiSubmode {
public:
    __aicore__ inline SplitVRowwiseMultiSubmode() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, SplitVTilingData* tiling, TPipe* pipe)
    {
        blockIdx = GetBlockIdx();
        maxTileLength = tiling->tileLength;
        splitNum = tiling->splitNum;
        outerLength = tiling->outerLength;
        totalInnerLength = tiling->totalInnerLength;
        printf("blockIdx: %u, splitNum: %u, outerLength: %llu, totalInnerLength: %llu\n", blockIdx, splitNum, outerLength, totalInnerLength);

        eachBaseSplitNumArr = tiling->eachBaseSplitNumArr;
        eachBaseSplitOffsetArr = tiling->eachBaseSplitOffsetArr;
        splitSubModeArr = tiling->splitSubModeArr;
        formerOuterLoopRowNumArr = tiling->formerOuterLoopRowNumArr;
        tailOuterLoopRowNumArr = tiling->tailOuterLoopRowNumArr;
        needCoreNumArr = tiling->needCoreNumArr;
        tailNumArr = tiling->tailNumArr;

        tileLoopNumArr = tiling->tileLoopNumArr;
        tileLengthArr = tiling->tileLengthArr;
        lastTileLengthArr = tiling->lastTileLengthArr;
        lastCoreTileLoopNumArr = tiling->lastCoreTileLoopNumArr;
        lastCoreTileLengthArr = tiling->lastCoreTileLengthArr;
        lastCoreLastTileLengthArr = tiling->lastCoreLastTileLengthArr;

        yListTensorDesc.Init((__gm__ void*)y);
        xGm.SetGlobalBuffer((__gm__ T*)x, tiling->totalLength);
        // yGm.SetGlobalBuffer((__gm__ T*)y, tiling->totalLength);

        pipe->InitBuffer(InQueX, split_v_kernel::kBufferNum, maxTileLength * sizeof(T));
        pipe->InitBuffer(OutQueY, split_v_kernel::kBufferNum, maxTileLength * sizeof(T));

        alignNum = split_v_kernel::GetAlignNum<T>();
    }

    __aicore__ inline void Process()
    {
        for (uint32_t splitIdx = 0; splitIdx < splitNum; ++splitIdx) {
            if (blockIdx >= needCoreNumArr[splitIdx]) {
                continue;
            }

            rowElems = eachBaseSplitNumArr[splitIdx];
            
            uint64_t splitLenth = rowElems * outerLength;
            yGm.SetGlobalBuffer((__gm__ T*)(yListTensorDesc.GetDataPtr<void *>(splitIdx)), splitLenth);
            uint64_t srcOffset = eachBaseSplitOffsetArr[splitIdx];
            uint64_t dstOffset = 0;

            if (blockIdx < tailNumArr[splitIdx]) {
                rows = formerOuterLoopRowNumArr[splitIdx];
                tileLength = tileLengthArr[splitIdx];
                tileNum = tileLoopNumArr[splitIdx];
                lastTileLength = lastTileLengthArr[splitIdx];
                srcOffset += rows * blockIdx * totalInnerLength;
                dstOffset += rows * blockIdx * rowElems;
            } else {
                rows = tailOuterLoopRowNumArr[splitIdx];
                tileLength = lastCoreTileLengthArr[splitIdx];
                tileNum = lastCoreTileLoopNumArr[splitIdx];
                lastTileLength = lastCoreLastTileLengthArr[splitIdx];
                const uint64_t rowOffset =
                    tailNumArr[splitIdx] * formerOuterLoopRowNumArr[splitIdx] +
                    (blockIdx - tailNumArr[splitIdx]) * tailOuterLoopRowNumArr[splitIdx];
                srcOffset += rowOffset * totalInnerLength;
                dstOffset += rowOffset * rowElems;
            }

            switch (splitSubModeArr[splitIdx]) {
                case 1:
                case 3:
                    ProcessModeLinear(srcOffset, dstOffset);
                    break;
                case 2:
                    ProcessModeStrided(srcOffset, dstOffset);
                    break;
                case 4:
                    ProcessModeOverlap(srcOffset, dstOffset);
                    break;
                case 5:
                    ProcessModeNarrow(srcOffset, dstOffset);
                    break;
                default:
                    break;
            }
        }
    }

private:
    __aicore__ inline void GetTileLength(uint32_t tileIdx, uint32_t& length, uint32_t& alignLength) const
    {
        length = (tileIdx < tileNum - 1) ? tileLength : lastTileLength;
        alignLength = split_v_kernel::AlignUp(length, alignNum);
    }

    __aicore__ inline void ProcessModeLinear(uint64_t srcOffset, uint64_t dstOffset)
    {
        for (uint32_t row = 0; row < rows; ++row) {
            for (uint32_t tileIdx = 0; tileIdx < tileNum; ++tileIdx) {
                uint32_t length = 0;
                uint32_t alignLength = 0;
                GetTileLength(tileIdx, length, alignLength);
                CopyIn1(tileIdx, srcOffset, length, alignLength);
                Compute1(alignLength);
                CopyOut1(tileIdx, dstOffset, length);
            }
            srcOffset += totalInnerLength;
            dstOffset += rowElems;
        }
    }

    __aicore__ inline void ProcessModeStrided(uint64_t srcOffset, uint64_t dstOffset)
    {
        for (uint32_t tileIdx = 0; tileIdx < tileNum; ++tileIdx) {
            uint32_t length = 0;
            uint32_t alignLength = 0;
            GetTileLength(tileIdx, length, alignLength);
            CopyInMulti(srcOffset, length, rowElems);
            Compute1(alignLength);
            CopyOut2(tileIdx, dstOffset, length);
            srcOffset += (length / rowElems) * totalInnerLength;
            dstOffset += length;
        }
    }

    __aicore__ inline void ProcessModeOverlap(uint64_t srcOffset, uint64_t dstOffset)
    {
        for (uint32_t row = 0; row < rows - 1; ++row) {
            for (uint32_t tileIdx = 0; tileIdx < tileNum; ++tileIdx) {
                uint32_t length = 0;
                uint32_t alignLength = 0;
                GetTileLength(tileIdx, length, alignLength);
                CopyIn1(tileIdx, srcOffset, alignLength, alignLength);
                Compute1(alignLength);
                CopyOut1(tileIdx, dstOffset, alignLength);
                PipeBarrier<PIPE_MTE3>();
            }
            srcOffset += totalInnerLength;
            dstOffset += rowElems;
        }

        for (uint32_t tileIdx = 0; tileIdx < tileNum - 1; ++tileIdx) {
            uint32_t length = 0;
            uint32_t alignLength = 0;
            GetTileLength(tileIdx, length, alignLength);
            CopyIn1(tileIdx, srcOffset, alignLength, alignLength);
            Compute1(alignLength);
            CopyOut1(tileIdx, dstOffset, alignLength);
            PipeBarrier<PIPE_MTE3>();
        }

        const uint32_t alignOff = tileLength % alignNum;
        for (uint32_t k = 0; k < 2; ++k) {
            const uint32_t alignLength = tileLength / alignNum * alignNum;
            CopyIn1(tileNum - 1, srcOffset, alignLength, alignLength);
            Compute1(alignLength);
            CopyOut1(tileNum - 1, dstOffset, alignLength);
            PipeBarrier<PIPE_MTE3>();
            srcOffset += alignOff;
            dstOffset += alignOff;
        }
    }

    __aicore__ inline void ProcessModeNarrow(uint64_t srcOffset, uint64_t dstOffset)
    {
        const uint64_t baseRowCount = (tileLength / rowElems / alignNum) * alignNum;
        for (uint32_t tileIdx = 0; tileIdx < tileNum; ++tileIdx) {
            const uint64_t rowCount = (tileIdx < tileNum - 1) ? baseRowCount : (rows - baseRowCount * tileIdx);
            uint32_t length = 0;
            uint32_t alignLength = 0;
            GetTileLength(tileIdx, length, alignLength);
            CopyIn2(srcOffset, rowElems, alignNum, rowCount);
            Compute1(alignLength);
            CopyOut2(tileIdx, dstOffset, length);
            srcOffset += rowCount * totalInnerLength;
            dstOffset += rowCount * rowElems;
        }
    }

    __aicore__ inline void CopyIn1(uint32_t idx, uint64_t srcOffset, uint32_t length, uint32_t alignLength)
    {
        LocalTensor<T> xLocal = InQueX.AllocTensor<T>();
        const uint64_t offset = srcOffset + idx * tileLength;
        if (idx < tileNum - 1) {
            DataCopy(xLocal, xGm[offset], length);
        } else {
            DataCopyParams dataCopyParams;
            DataCopyPadParams dataCopyPadParams;
            split_v_kernel::InitTailPadParams<T>(length, alignLength, dataCopyParams, dataCopyPadParams);
            DataCopyPad(xLocal, xGm[offset], dataCopyParams, dataCopyPadParams);
        }
        InQueX.EnQue<T>(xLocal);
    }

    __aicore__ inline void CopyIn2(uint64_t srcOffset, uint64_t length, uint64_t alignLength, uint64_t rowCount)
    {
        LocalTensor<T> xLocal = InQueX.AllocTensor<T>();
        uint64_t dstOffset = 0;
        for (uint32_t i = 0; i < rowCount; ++i) {
            DataCopyParams dataCopyParams;
            DataCopyPadParams dataCopyPadParams;
            split_v_kernel::InitTailPadParams<T>(length, alignLength, dataCopyParams, dataCopyPadParams);
            DataCopyPad(xLocal[i * alignNum], xGm[srcOffset], dataCopyParams, dataCopyPadParams);
            for (uint32_t j = 0; j < length; ++j) {
                xLocal.SetValue(dstOffset + j, xLocal.GetValue(i * alignNum + j));
            }
            dstOffset += length;
            srcOffset += totalInnerLength;
        }
        InQueX.EnQue<T>(xLocal);
    }

    __aicore__ inline void CopyInMulti(uint64_t srcOffset, uint64_t length, uint64_t rowElems)
    {
        const uint16_t rowCount = length / rowElems;
        LocalTensor<T> xLocal = InQueX.AllocTensor<T>();
        DataCopyParams dataCopyParams = {rowCount, 0, 0, 0};
        const uint16_t blockLen = rowElems / alignNum;
        dataCopyParams.blockLen = blockLen;
        dataCopyParams.srcStride = totalInnerLength / alignNum - blockLen;
        DataCopy(xLocal, xGm[srcOffset], dataCopyParams);
        InQueX.EnQue<T>(xLocal);
    }

    __aicore__ inline void Compute1(uint64_t length)
    {
        LocalTensor<T> xLocal = InQueX.DeQue<T>();
        LocalTensor<T> yLocal = OutQueY.AllocTensor<T>();
        DataCopy(yLocal, xLocal, length);
        OutQueY.EnQue<T>(yLocal);
        InQueX.FreeTensor(xLocal);
    }

    __aicore__ inline void CopyOut1(uint32_t idx, uint64_t dstOffset, uint32_t length)
    {
        LocalTensor<T> yLocal = OutQueY.DeQue<T>();
        const uint64_t offset = dstOffset + idx * tileLength;
        if (idx < tileNum - 1) {
            DataCopy(yGm[offset], yLocal, length);
        } else {
            DataCopyParams dataCopyParams;
            split_v_kernel::InitTailCopyOutParams<T>(length, dataCopyParams);
            DataCopyPad(yGm[offset], yLocal, dataCopyParams);
        }
        OutQueY.FreeTensor(yLocal);
    }

    __aicore__ inline void CopyOut2(uint32_t idx, uint64_t dstOffset, uint32_t length)
    {
        LocalTensor<T> yLocal = OutQueY.DeQue<T>();
        if (idx < tileNum - 1) {
            DataCopy(yGm[dstOffset], yLocal, length);
        } else {
            DataCopyParams dataCopyParams;
            split_v_kernel::InitTailCopyOutParams<T>(length, dataCopyParams);
            DataCopyPad(yGm[dstOffset], yLocal, dataCopyParams);
        }
        OutQueY.FreeTensor(yLocal);
    }

private:
    GlobalTensor<T> xGm, yGm;
    ListTensorDesc yListTensorDesc;
    TQue<TPosition::VECIN, 1> InQueX;
    TQue<TPosition::VECOUT, 1> OutQueY;

    const uint64_t* eachBaseSplitNumArr;
    const uint64_t* eachBaseSplitOffsetArr;
    const uint32_t* splitSubModeArr;
    const uint64_t* formerOuterLoopRowNumArr;
    const uint64_t* tailOuterLoopRowNumArr;
    const uint64_t* needCoreNumArr;
    const uint64_t* tailNumArr;

    const uint32_t* tileLoopNumArr;
    const uint32_t* tileLengthArr;
    const uint32_t* lastTileLengthArr;
    const uint32_t* lastCoreTileLoopNumArr;
    const uint32_t* lastCoreTileLengthArr;
    const uint32_t* lastCoreLastTileLengthArr;

    uint32_t maxTileLength;
    uint32_t splitNum;
    uint32_t blockIdx;
    uint32_t tileLength;
    uint32_t tileNum;
    uint32_t lastTileLength;
    uint32_t rows;
    uint64_t outerLength;
    uint64_t totalInnerLength;
    uint64_t rowElems;
    uint32_t alignNum;
};
