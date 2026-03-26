#include "split_v_kernel_common.h"

template<typename T>
class SplitVContiguousPartition {
public:
    __aicore__ inline SplitVContiguousPartition() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, SplitVTilingData* tiling, TPipe* pipe)
    {

        this->tileLength = tiling->tileLength;
        this->needCoreNumArr = tiling->needCoreNumArr;
        this->eachCoreLengthArr = tiling->eachCoreLengthArr;
        this->tileLoopNumArr = tiling->tileLoopNumArr;
        this->lastCoreTileLoopNumArr = tiling->lastCoreTileLoopNumArr;
        this->lastTileLengthArr = tiling->lastTileLengthArr;
        this->lastCoreLastTileLengthArr = tiling->lastCoreLastTileLengthArr;
        this->baseOffsetArr = tiling->baseOffsetArr;
        this->totalLength = tiling->totalLength;
        this->blockIdx = GetBlockIdx();
        this->splitNum = tiling->splitNum;

        yListTensorDesc.Init((__gm__ void*)y);
        xGm.SetGlobalBuffer((__gm__ T*)x, this->totalLength);
        //yGm.SetGlobalBuffer((__gm__ T*)y, this->totalLength);

        pipe->InitBuffer(InQueX, split_v_kernel::kBufferNum, this->tileLength * sizeof(T));
        pipe->InitBuffer(OutQueY, split_v_kernel::kBufferNum, this->tileLength * sizeof(T));
    }

    __aicore__ inline void Process()
    {
        const uint32_t alignNum = split_v_kernel::GetAlignNum<T>();
        for (uint32_t i = 0; i < splitNum; ++i) {
            if (blockIdx >= needCoreNumArr[i]) {
                continue;
            }

            if (blockIdx < needCoreNumArr[i] - 1) {
                lastTileLength = lastTileLengthArr[i];
                tileLoopNum = tileLoopNumArr[i];
            } else {
                lastTileLength = lastCoreLastTileLengthArr[i];
                tileLoopNum = lastCoreTileLoopNumArr[i];
            }

            const uint64_t splitLength = i < splitNum - 1 ? baseOffsetArr[i + 1] - baseOffsetArr[i] 
                                            : totalLength - baseOffsetArr[i];
            
            yGm.SetGlobalBuffer((__gm__ T*)(yListTensorDesc.GetDataPtr<void *>(i)), splitLength);

            const uint64_t splitCoreOffset = blockIdx * eachCoreLengthArr[i];
            const uint64_t splitOffset = baseOffsetArr[i] + splitCoreOffset;
            for (uint32_t j = 0; j < tileLoopNum; ++j) {
                const uint32_t length = (j < tileLoopNum - 1) ? tileLength : lastTileLength;
                const uint32_t alignLength = split_v_kernel::AlignUp(length, alignNum);
                CopyIn(j, splitOffset, length, alignLength);
                Compute(alignLength);
                CopyOut(j, splitCoreOffset, length);
            }
        }
    }

private:
    __aicore__ inline void CopyIn(uint32_t idx, uint64_t splitOffset, uint32_t length, uint32_t alignLength)
    {
        LocalTensor<T> xLocal = InQueX.AllocTensor<T>();
        const uint64_t offset = splitOffset + idx * tileLength;
        if (idx < tileLoopNum - 1) {
            DataCopy(xLocal, xGm[offset], length);
        } else {
            DataCopyParams dataCopyParams;
            DataCopyPadParams dataCopyPadParams;
            split_v_kernel::InitTailPadParams<T>(length, alignLength, dataCopyParams, dataCopyPadParams);
            DataCopyPad(xLocal, xGm[offset], dataCopyParams, dataCopyPadParams);
        }
        InQueX.EnQue<T>(xLocal);
    }

    __aicore__ inline void Compute(uint32_t length)
    {
        LocalTensor<T> xLocal = InQueX.DeQue<T>();
        LocalTensor<T> yLocal = OutQueY.AllocTensor<T>();
        DataCopy(yLocal, xLocal, length);
        OutQueY.EnQue<T>(yLocal);
        InQueX.FreeTensor(xLocal);
    }

    __aicore__ inline void CopyOut(uint32_t idx, uint64_t splitOffset, uint32_t length)
    {
        LocalTensor<T> yLocal = OutQueY.DeQue<T>();
        const uint64_t offset = splitOffset + idx * tileLength;
        if (idx < tileLoopNum - 1) {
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
    const uint64_t* needCoreNumArr;
    const uint64_t* eachCoreLengthArr;
    const uint32_t* tileLoopNumArr;
    const uint32_t* lastCoreTileLoopNumArr;
    const uint32_t* lastTileLengthArr;
    const uint32_t* lastCoreLastTileLengthArr;
    const uint64_t* baseOffsetArr;

    uint32_t tileLength;
    uint64_t totalLength;
    uint64_t splitNum;
    uint32_t blockIdx;
    uint32_t lastTileLength;
    uint32_t tileLoopNum;
};
