#include "split_v_kernel_common.h"

template<typename T>
class SplitVFp16PrefixOptimized {
public:
    __aicore__ inline SplitVFp16PrefixOptimized() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, SplitVTilingData* tiling, TPipe* pipe)
    {
        blockIdx = GetBlockIdx();
        tileLength = tiling->tileLength;
        splitSizes = tiling->splitSizes;
        totalInnerLength = tiling->totalInnerLength;
        innerLength = tiling->innerLength;
        outerLength = tiling->outerLength;
        splitNum = tiling->splitNum;

        alignNum = split_v_kernel::GetAlignNum<T>();
        maxRowCount = 16 * alignNum;
        rowOffset = blockIdx * tiling->tileLoopNum * maxRowCount;

        if (blockIdx < tiling->needCoreNum - 1) {
            tileLoopNum = tiling->tileLoopNum;
            lastTileLength = tiling->lastTileLength;
        } else {
            tileLoopNum = tiling->lastCoreTileLoopNum;
            lastTileLength = tiling->lastCoreLastTileLength;
        }

        preSplitElems = 0;
        for (uint32_t i = 0; i + 1 < splitNum; ++i) {
            preSplitElems += splitSizes[i];
        }

        yListTensorDesc.Init((__gm__ void*)y);
        xGm.SetGlobalBuffer((__gm__ T*)x, tiling->totalLength);
        // yGm.SetGlobalBuffer((__gm__ T*)y, tiling->totalLength);

        pipe->InitBuffer(InQueX, split_v_kernel::kBufferNum, tileLength * sizeof(T));
        pipe->InitBuffer(OutQueY, split_v_kernel::kBufferNum, tileLength * sizeof(T));
    }

    __aicore__ inline void Process()
    {
        uint64_t srcOffset = rowOffset * totalInnerLength;
        uint64_t dstRowOffset = rowOffset;

        for (uint32_t i = 0; i < tileLoopNum; ++i) {
            if (i == tileLoopNum - 1 && lastTileLength != maxRowCount) {
                srcOffset = (outerLength - maxRowCount) * totalInnerLength;
                dstRowOffset = outerLength - maxRowCount;
            }

            CopyInPre(srcOffset);
            ComputePre();
            CopyOutPre(dstRowOffset);

            const uint64_t lastSplitRowElems = splitSizes[splitNum - 1] * innerLength;
            CopyInLastOne(srcOffset + preSplitElems * innerLength, lastSplitRowElems);
            ComputeLastOne(maxRowCount * lastSplitRowElems);
            CopyOutLastOne(dstRowOffset * lastSplitRowElems, maxRowCount * lastSplitRowElems);

            srcOffset += maxRowCount * totalInnerLength;
            dstRowOffset += maxRowCount;
        }
    }

private:
    __aicore__ inline void CopyInPre(uint64_t srcOffset)
    {
        LocalTensor<T> xLocal = InQueX.AllocTensor<T>();
        constexpr uint32_t kRowGroup = 16;
        for (uint32_t i = 0; i < kRowGroup; ++i) {
            DataCopyParams dataCopyParams = {0, 0, 0, 0};
            dataCopyParams.blockCount = maxRowCount / kRowGroup;
            dataCopyParams.blockLen = 1;
            dataCopyParams.srcStride = totalInnerLength - 1;
            dataCopyParams.dstStride = kRowGroup - 1;
            DataCopy(xLocal[i * alignNum], xGm[srcOffset], dataCopyParams);
            srcOffset += totalInnerLength;
        }
        InQueX.EnQue<T>(xLocal);
    }

    __aicore__ inline void CopyInLastOne(uint64_t srcOffset, uint64_t length)
    {
        LocalTensor<T> xLocal = InQueX.AllocTensor<T>();
        constexpr uint32_t kRowGroup = 16;
        for (uint32_t i = 0; i < kRowGroup; ++i) {
            DataCopyParams dataCopyParams = {0, 0, 0, 0};
            dataCopyParams.blockCount = maxRowCount / kRowGroup;
            dataCopyParams.blockLen = length / alignNum;
            dataCopyParams.srcStride = totalInnerLength - length / alignNum;
            dataCopyParams.dstStride = (kRowGroup - 1) * (length / alignNum);
            DataCopy(xLocal[i * length], xGm[srcOffset], dataCopyParams);
            srcOffset += totalInnerLength;
        }
        InQueX.EnQue<T>(xLocal);
    }

    __aicore__ inline void ComputePre()
    {
        LocalTensor<T> xLocal = InQueX.DeQue<T>();
        LocalTensor<T> yLocal = OutQueY.AllocTensor<T>();
        uint64_t srcOffset = 0;
        uint64_t dstOffset = 0;

        for (uint32_t i = 0; i + 1 < splitNum; ++i) {
            const uint64_t rowElems = splitSizes[i] * innerLength;
            for (uint32_t row = 0; row < maxRowCount; ++row) {
                for (uint32_t col = 0; col < rowElems; ++col) {
                    yLocal.SetValue(dstOffset + row * rowElems + col, xLocal.GetValue(row * alignNum + srcOffset + col));
                }
            }
            dstOffset += maxRowCount * rowElems;
            srcOffset += rowElems;
        }

        OutQueY.EnQue<T>(yLocal);
        InQueX.FreeTensor(xLocal);
    }

    __aicore__ inline void ComputeLastOne(uint64_t length)
    {
        LocalTensor<T> xLocal = InQueX.DeQue<T>();
        LocalTensor<T> yLocal = OutQueY.AllocTensor<T>();
        DataCopy(yLocal, xLocal, length);
        OutQueY.EnQue<T>(yLocal);
        InQueX.FreeTensor(xLocal);
    }

    __aicore__ inline void CopyOutPre(uint64_t dstRowOffset)
    {
        LocalTensor<T> yLocal = OutQueY.DeQue<T>();
        uint64_t srcOffset = 0;
        // uint64_t dstOffset = 0;
        for (uint32_t i = 0; i + 1 < splitNum; ++i) {
           yGm.SetGlobalBuffer((__gm__ T*)(yListTensorDesc.GetDataPtr<void *>(i)), splitSizes[i] * innerLength * outerLength);
            const uint64_t rowElems = splitSizes[i] * innerLength;
           DataCopy(yGm[dstRowOffset * rowElems], yLocal[srcOffset], rowElems * maxRowCount);
            srcOffset += rowElems * maxRowCount;
            // dstOffset += rowElems * outerLength;
        }
        OutQueY.FreeTensor(yLocal);
    }

    __aicore__ inline void CopyOutLastOne(uint64_t dstOffset, uint64_t length)
    {
        LocalTensor<T> yLocal = OutQueY.DeQue<T>();
        yGm.SetGlobalBuffer((__gm__ T*)(yListTensorDesc.GetDataPtr<void *>(splitNum - 1)), splitSizes[splitNum - 1] * innerLength * outerLength);
        DataCopy(yGm[dstOffset], yLocal, length);
        OutQueY.FreeTensor(yLocal);
    }

private:
    GlobalTensor<T> xGm, yGm;
    ListTensorDesc yListTensorDesc;
    TQue<TPosition::VECIN, 1> InQueX;
    TQue<TPosition::VECOUT, 1> OutQueY;

    uint64_t blockIdx;
    uint32_t tileLoopNum;
    uint32_t lastTileLength;
    uint32_t tileLength;

    uint64_t rowOffset;
    uint32_t alignNum;
    uint32_t maxRowCount;
    uint64_t outerLength;
    uint64_t totalInnerLength;
    uint64_t innerLength;
    uint64_t splitNum;
    uint64_t preSplitElems;
    const uint64_t* splitSizes;
};
