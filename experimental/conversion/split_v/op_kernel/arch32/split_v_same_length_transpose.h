#include "split_v_kernel_common.h"
#include "tiling/transpose/confusion_transpose.h"

template <typename T>
class SplitVSameLengthTranspose {
public:
    static constexpr uint32_t kTileSide = 16;

    __aicore__ inline SplitVSameLengthTranspose() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, SplitVTilingData* tiling, TPipe* pipe)
    {
        blockIdx = GetBlockIdx();
        needCoreNum = tiling->needCoreNum;
        splitNum = tiling->splitNum;
        outerLength = tiling->outerLength;
        maxSeg = tiling->maxSeg;
        tileLength = tiling->tileLength;
        shareBufferLength = static_cast<uint32_t>(tiling->shareBufferLength);
        confusionTransposeTilingData = tiling->confusionTransposeTilingData;

        segLoopNum = 0;
        srcOffset = 0;
        dstOffset = 0;
        if (blockIdx < needCoreNum) {
            if (blockIdx < tiling->outerTail) {
                segLoopNum = tiling->formerAssignmentNum;
                srcOffset = blockIdx * tiling->formerAssignmentNum * tileLength;
                dstOffset = blockIdx * tiling->formerAssignmentNum * maxSeg * split_v_kernel::kTransSize;
            } else {
                segLoopNum = tiling->tailAssignmentNum2;
                srcOffset = (tiling->outerTail * tiling->formerAssignmentNum +
                            (blockIdx - tiling->outerTail) * tiling->tailAssignmentNum2) * tileLength;
                dstOffset = (tiling->outerTail * tiling->formerAssignmentNum +
                            (blockIdx - tiling->outerTail) * tiling->tailAssignmentNum2) *
                            maxSeg * split_v_kernel::kTransSize;
            }
        }

        if (blockIdx == needCoreNum - 1) {
            lastCoreLastSegCount = tiling->lastCoreLastSegCount;
            lastCoreLastRowCount = tiling->lastCorelastRowCount;
        }

        yListTensorDesc.Init((__gm__ void*)y);
        xGm.SetGlobalBuffer((__gm__ T*)x, tiling->totalLength);

        pipe->InitBuffer(inQueueX, split_v_kernel::kBufferNum, split_v_kernel::kTransSize * sizeof(T));
        pipe->InitBuffer(outQueueY, split_v_kernel::kBufferNum, split_v_kernel::kTransSize * sizeof(T));
        pipe->InitBuffer(shareBuffer, shareBufferLength);

        shareBufferTensor = shareBuffer.Get<uint8_t>();
        split_v_kernel::InitTailPadParams<T>(splitNum, kTileSide, copyInParams, padParams);
    }

    __aicore__ inline void Process()
    {
        if (blockIdx >= needCoreNum) {
            return;
        }

        for (uint64_t i = 0; i < segLoopNum; ++i) {
            ProcessRows(srcOffset, dstOffset, static_cast<uint32_t>(maxSeg * split_v_kernel::kTransSize));
            srcOffset += tileLength;
            dstOffset += maxSeg * split_v_kernel::kTransSize;
        }

        if (lastCoreLastSegCount > 0) {
            const uint32_t rowCount = static_cast<uint32_t>(lastCoreLastSegCount * split_v_kernel::kTransSize);
            ProcessRows(srcOffset, dstOffset, rowCount);
            srcOffset += static_cast<uint64_t>(rowCount) * splitNum;
            dstOffset += rowCount;
        }

        if (lastCoreLastRowCount > 0) {
            ProcessRows(srcOffset, dstOffset, static_cast<uint32_t>(lastCoreLastRowCount));
        }
    }

private:
    __aicore__ inline void ProcessRows(uint64_t srcBaseOffset, uint64_t dstBaseOffset, uint32_t rowCount)
    {
        const uint32_t tileLoopNum = (rowCount + kTileSide - 1) / kTileSide;
        for (uint32_t i = 0; i < tileLoopNum; ++i) {
            CopyIn(i, srcBaseOffset, rowCount);
            Compute();
            CopyOut(i, dstBaseOffset, rowCount);
        }
    }

    __aicore__ inline void CopyIn(uint32_t progress, uint64_t srcBaseOffset, uint32_t rowCount)
    {
        const uint32_t rowOffset = progress * kTileSide;
        const uint32_t remainRows = rowCount - rowOffset;
        const uint32_t validRows = remainRows > kTileSide ? kTileSide : remainRows;
        LocalTensor<T> tileIn = inQueueX.AllocTensor<T>();
        //Duplicate<T>(tileIn, static_cast<T>(0), split_v_kernel::kTransSize);
        PipeBarrier<PIPE_ALL>();

        DataCopyParams copyTileParams = copyInParams;
        copyTileParams.blockCount = static_cast<uint16_t>(validRows);
        DataCopyPad(tileIn, xGm[srcBaseOffset + static_cast<uint64_t>(rowOffset) * splitNum], copyTileParams, padParams);
        inQueueX.EnQue<T>(tileIn);
    }

    __aicore__ inline void Compute()
    {
        LocalTensor<T> tileIn = inQueueX.DeQue<T>();
        LocalTensor<T> tileOut = outQueueY.AllocTensor<T>();
        AscendC::Transpose(tileOut, tileIn, shareBufferTensor, AscendC::TransposeType::TRANSPOSE_ND2ND_ONLY,
                           confusionTransposeTilingData);
        outQueueY.EnQue<T>(tileOut);
        inQueueX.FreeTensor(tileIn);
    }

    __aicore__ inline void CopyOut(uint32_t progress, uint64_t dstBaseOffset, uint32_t rowCount)
    {
        const uint32_t rowOffset = progress * kTileSide;
        const uint32_t remainRows = rowCount - rowOffset;
        const uint32_t validRows = remainRows > kTileSide ? kTileSide : remainRows;
        LocalTensor<T> tileOut = outQueueY.DeQue<T>();
        for (uint32_t i = 0; i < splitNum; ++i) {
            yGm.SetGlobalBuffer((__gm__ T*)(yListTensorDesc.GetDataPtr<void*>(i)), outerLength);
            if (validRows == kTileSide) {
                DataCopy(yGm[dstBaseOffset + rowOffset], tileOut[i * kTileSide], kTileSide);
                continue;
            }

            DataCopyParams copyOutParams;
            split_v_kernel::InitTailCopyOutParams<T>(validRows, copyOutParams);
            DataCopyPad(yGm[dstBaseOffset + rowOffset], tileOut[i * kTileSide], copyOutParams);
        }
        outQueueY.FreeTensor(tileOut);
    }

private:
    GlobalTensor<T> xGm;
    GlobalTensor<T> yGm;
    ListTensorDesc yListTensorDesc;
    TQue<TPosition::VECIN, split_v_kernel::kBufferNum> inQueueX;
    TQue<TPosition::VECOUT, split_v_kernel::kBufferNum> outQueueY;
    TBuf<TPosition::VECCALC> shareBuffer;
    LocalTensor<uint8_t> shareBufferTensor;

    uint32_t blockIdx = 0;
    uint32_t needCoreNum = 0;
    uint32_t splitNum = 0;
    uint32_t tileLength = 0;
    uint32_t shareBufferLength = 0;
    uint64_t outerLength = 0;
    uint64_t maxSeg = 0;
    uint64_t segLoopNum = 0;
    uint64_t srcOffset = 0;
    uint64_t dstOffset = 0;
    uint64_t lastCoreLastSegCount = 0;
    uint64_t lastCoreLastRowCount = 0;
    DataCopyParams copyInParams;
    DataCopyPadParams padParams;
    ConfusionTransposeTiling confusionTransposeTilingData;
};

