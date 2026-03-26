#include "split_v_kernel_common.h"

template<typename T>
class SplitVSingleSplitCopy {
public:
    __aicore__ inline SplitVSingleSplitCopy() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, SplitVTilingData* tiling, TPipe* pipe)
    {
        const uint32_t blockIdx = GetBlockIdx();
        yListTensorDesc.Init((__gm__ void*)y);

        if (blockIdx < tiling->needCoreNum - 1) {
            this->coreLength = tiling->formerCoreLength;
            this->tileLoopNum = tiling->tileLoopNum;
            this->lastTileLength = tiling->lastTileLength;
            this->tileLength = tiling->tileLength;
        } else {
            this->coreLength = tiling->tailCoreLength;
            this->tileLoopNum = tiling->lastCoreTileLoopNum;
            this->lastTileLength = tiling->lastCoreLastTileLength;
            this->tileLength = tiling->lastCoreTileLength;
        }

        xGm.SetGlobalBuffer((__gm__ T*)x + tiling->formerCoreLength * blockIdx, this->coreLength);
        yGm.SetGlobalBuffer((__gm__ T*)(yListTensorDesc.GetDataPtr<void *>(0)) + tiling->formerCoreLength * blockIdx, this->coreLength);

        // DumpTensor(yGm, 28, 16);
        pipe->InitBuffer(QueBind, split_v_kernel::kBufferNum, this->tileLength * sizeof(T));
        // pipe->InitBuffer(OutQueY, split_v_kernel::kBufferNum, this->tileLength * sizeof(T));
    }

    __aicore__ inline void Process()
    {
        const uint32_t alignNum = split_v_kernel::GetAlignNum<T>();
        for (uint32_t i = 0; i < this->tileLoopNum; ++i) {
            const uint32_t length = (i < this->tileLoopNum - 1) ? this->tileLength : this->lastTileLength;
            const uint32_t alignedLength = split_v_kernel::AlignUp(length, alignNum);
            CopyIn(i, length, alignedLength);
            // Compute(alignedLength);
            CopyOut(i, length, alignedLength);
        }
    }

private:
    __aicore__ inline void CopyIn(uint32_t idx, uint32_t length, uint32_t alignedLength)
    {
        LocalTensor<T> xLocal = QueBind.AllocTensor<T>();
        const uint64_t offset = idx * this->tileLength;
        if (length == alignedLength) {
            DataCopy(xLocal, xGm[offset], length);
        } else {
            DataCopyParams dataCopyParams;
            DataCopyPadParams dataCopyPadParams;
            split_v_kernel::InitTailPadParams<T>(length, alignedLength, dataCopyParams, dataCopyPadParams);
            DataCopyPad(xLocal, xGm[offset], dataCopyParams, dataCopyPadParams);
        }
        QueBind.EnQue<T>(xLocal);
    }

    // __aicore__ inline void Compute(uint32_t alignedLength)
    // {
    //     LocalTensor<T> xLocal = InQueX.DeQue<T>();
    //     LocalTensor<T> yLocal = OutQueY.AllocTensor<T>();
    //     DataCopy(yLocal, xLocal, alignedLength);
    //     OutQueY.EnQue<T>(yLocal);
    //     InQueX.FreeTensor(xLocal);
    // }

    __aicore__ inline void CopyOut(uint32_t idx, uint32_t length, uint32_t alignedLength)
    {
        LocalTensor<T> yLocal = QueBind.DeQue<T>();
        const uint64_t offset = idx * this->tileLength;
        if (length == alignedLength) {
            DataCopy(yGm[offset], yLocal, length);
        } else {
            DataCopyParams dataCopyParams;
            split_v_kernel::InitTailCopyOutParams<T>(length, dataCopyParams);
            DataCopyPad(yGm[offset], yLocal, dataCopyParams);
        }
        QueBind.FreeTensor(yLocal);
    }

private:
    GlobalTensor<T> xGm, yGm;
    ListTensorDesc yListTensorDesc;
    // TQue<TPosition::VECIN, 1> InQueX;
    // TQue<TPosition::VECOUT, 1> OutQueY;
    TQueBind<TPosition::VECIN, TPosition::VECOUT, 1> QueBind;
    uint64_t coreLength;
    uint32_t tileLoopNum;
    uint32_t lastTileLength;
    uint32_t tileLength;
};
