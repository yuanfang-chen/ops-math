#include "split_v_kernel_common.h"

template<typename T>
class SplitVSingleRowMultiSplit {
public:
    __aicore__ inline SplitVSingleRowMultiSplit() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, SplitVTilingData* tiling, TPipe* pipe)
    {
        blockIdx = GetBlockIdx();
        gmOffset = 0;
        totalLength = 0;

        tileLength = tiling->tileLength;
        splitNum = tiling->splitNum;
        innerLength = tiling->innerLength;
        splitSizes = tiling->splitSizes;
        maxTileLength = tiling->tileLength;
        tileLengthArr = tiling->tileLengthArr;
        tileLoopLengthArr = tiling->tileLoopNumArr;
        lastTileLengthArr = tiling->lastTileLengthArr;
        outerLength = tiling->outerLength;

        yListTensorDesc.Init((__gm__ void *)y);

        if (blockIdx < tiling->outerTail) {
            ownNum = tiling->formerAssignmentNum;
            splitOffset = blockIdx * tiling->formerAssignmentNum;
        } else {
            ownNum = tiling->tailAssignmentNum2;
            splitOffset = tiling->outerTail * tiling->formerAssignmentNum +
                          (blockIdx - tiling->outerTail) * tiling->tailAssignmentNum2;
        }

        for (uint32_t i = 0; i < splitOffset; ++i) {
            gmOffset += splitSizes[i] * innerLength;
        }
        for (uint32_t i = splitOffset; i < splitOffset + ownNum; ++i) {
            totalLength += splitSizes[i] * innerLength;
        }

        xGm.SetGlobalBuffer((__gm__ T*)x + gmOffset, totalLength);

        pipe->InitBuffer(InQueX, split_v_kernel::kBufferNum, maxTileLength * sizeof(T));
        pipe->InitBuffer(OutQueY, split_v_kernel::kBufferNum, maxTileLength * sizeof(T));

        alignNum = split_v_kernel::GetAlignNum<T>();
    }

    __aicore__ inline void Process()
    {
        gmOffset = 0;
        for(int i = splitOffset; i < splitOffset + ownNum; i++){
            uint32_t tileLength = tileLengthArr[i];
            uint32_t tileNum = tileLoopLengthArr[i];
            uint32_t lastTileLength = lastTileLengthArr[i];
            uint64_t splitLength = splitSizes[i] * innerLength * outerLength;
            yGm.SetGlobalBuffer((__gm__ T*)yListTensorDesc.GetDataPtr<void *>(i), splitLength);
            for (uint32_t j = 0; j < tileNum; ++j) {
                const uint32_t length = (j < tileNum - 1) ? tileLength : lastTileLength;
                const uint32_t alignLength = split_v_kernel::AlignUp(length, alignNum);
                CopyIn(j, length, alignLength, gmOffset);
                Compute(alignLength);
                CopyOut(j, length);
            }
            gmOffset += splitLength;
        }
    }

private:
    __aicore__ inline void CopyIn(uint32_t idx, uint32_t length, uint32_t alignLength, uint64_t offset)
    {
        LocalTensor<T> xLocal = InQueX.AllocTensor<T>();
        offset += idx * tileLength;
        if (idx < tileNum - 1) {
            DataCopy(xLocal, xGm[offset], length);
        } else {
            DataCopyParams dataCopyParams;
            DataCopyPadParams dataCopyPadParams;
            split_v_kernel::InitTailPadParams<T>(length, alignLength, dataCopyParams, dataCopyPadParams);
            DataCopyPad(xLocal, xGm[offset], dataCopyParams, dataCopyPadParams);
        }
        InQueX.EnQue(xLocal);
    }

    __aicore__ inline void Compute(uint32_t alignLength)
    {
        LocalTensor<T> xLocal = InQueX.DeQue<T>();
        LocalTensor<T> yLocal = OutQueY.AllocTensor<T>();
        DataCopy(yLocal, xLocal, alignLength);
        OutQueY.EnQue(yLocal);
        InQueX.FreeTensor(xLocal);
    }

    __aicore__ inline void CopyOut(uint32_t idx, uint32_t length)
    {
        LocalTensor<T> yLocal = OutQueY.DeQue<T>();
        const uint64_t offset = idx * tileLength;
        if (idx < tileNum - 1) {
            DataCopy(yGm[offset], yLocal, length);
        } else {
            DataCopyParams dataCopyParams;
            split_v_kernel::InitTailCopyOutParams<T>(length, dataCopyParams);
            DataCopyPad(yGm[offset], yLocal, dataCopyParams);
        }
        OutQueY.FreeTensor(yLocal);
    }

private:
    GlobalTensor<T> xGm, yGm;
    ListTensorDesc yListTensorDesc;
    TQue<TPosition::VECIN, 1> InQueX;
    TQue<TPosition::VECOUT, 1> OutQueY;
    const uint64_t* splitSizes;
    const uint32_t* tileLengthArr;
    const uint32_t* tileLoopLengthArr;
    const uint32_t* lastTileLengthArr;
    uint64_t tileLength;
    uint64_t tileNum;
    uint64_t lastTileLength;
    uint32_t splitOffset;
    uint32_t splitNum;
    uint32_t ownNum;
    uint32_t alignNum;
    uint32_t blockIdx;
    uint64_t gmOffset;
    uint64_t totalLength;
    uint64_t innerLength;
    uint64_t outerLength;
    uint32_t maxTileLength;
};
