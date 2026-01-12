#ifndef HYPOT_BROADCAST_3_H
#define HYPOT_BROADCAST_3_H
#include "kernel_operator.h"
#include "my_kernel.h"
using namespace AscendC;

constexpr uint32_t BufferNum_broadcast_3 = 1;
template <typename T>
class KernelHypot_broadcast_3 {
public:
    __aicore__ inline KernelHypot_broadcast_3() {}
    __aicore__ inline void Init(GM_ADDR input, GM_ADDR other, GM_ADDR out, uint32_t smallSize, uint32_t incSize, uint32_t formerNum, uint32_t totalSize,
                                uint32_t *mmInputDims, uint32_t *mmOtherDims, uint32_t *mmOutputDims, uint8_t nOutputDims, TPipe *pipeIn) {
        this->pipe = pipeIn;
        this->mmInputDims = mmInputDims;
        this->mmOtherDims = mmOtherDims;
        this->mmOutputDims = mmOutputDims;
        this->nOutputDims = nOutputDims;
        this->totalSize = totalSize;

        this->D = mmOutputDims[0];
        this->H = mmOutputDims[1];
        this->W = mmOutputDims[2];

        this->beginIndex = 0;
        if (GetBlockIdx() < formerNum) {
            this->size = smallSize + incSize;
            beginIndex = this->size * GetBlockIdx();
        } else {
            this->size = smallSize;
            beginIndex = this->size * GetBlockIdx() + formerNum * incSize;
        }
        if (beginIndex + size > D) {
            this->size = D - beginIndex;
        }
        inputGm.SetGlobalBuffer((__gm__ T *)input + beginIndex * H * W, totalSize);
        otherGm.SetGlobalBuffer((__gm__ T *)other + beginIndex * W, totalSize);
        outGm.SetGlobalBuffer((__gm__ T *)out + beginIndex * H * W, totalSize);

        real_W = (W * sizeof(T) + 31) / 32 * 32 / sizeof(T);
        if constexpr (std::is_same<T, float>::value) {
            uint32_t max_x = 63 * 1024 / (real_W * sizeof(T)) / BufferNum_broadcast_3;
            n_lines_per_iter = (H > max_x) ? max_x : H;
            this->n_elements_per_iter = n_lines_per_iter * real_W;
            uint32_t spaceSize = n_elements_per_iter * sizeof(T);
            this->bigLoopTimes = size;
            this->smallLoopTimes = (H + n_lines_per_iter - 1) / n_lines_per_iter;
            pipe->InitBuffer(inputBuf, BufferNum_broadcast_3, spaceSize);
            pipe->InitBuffer(otherBuf, BufferNum_broadcast_3, spaceSize);
            pipe->InitBuffer(outBuf, BufferNum_broadcast_3, spaceSize + 32);
        } else {
            uint32_t max_x = 27 * 1024 / (real_W * sizeof(T)) / BufferNum_broadcast_3;
            n_lines_per_iter = (H > max_x) ? max_x : H;
            this->n_elements_per_iter = n_lines_per_iter * real_W;
            uint32_t spaceSize = n_elements_per_iter * sizeof(T);
            this->bigLoopTimes = size;
            this->smallLoopTimes = (H + n_lines_per_iter - 1) / n_lines_per_iter;

            pipe->InitBuffer(inputBuf, BufferNum_broadcast_3, spaceSize + 256);
            pipe->InitBuffer(otherBuf, BufferNum_broadcast_3, spaceSize + 256);
            pipe->InitBuffer(outBuf, BufferNum_broadcast_3, spaceSize + 256);
            pipe->InitBuffer(tmpBuf, BufferNum_broadcast_3, spaceSize * 4 + 256);
        }
    }
    __aicore__ inline void Process_iter(uint32_t otherLocal_offset) {
        DataCopyExtParams copyParams{(uint16_t)1, (uint32_t)(W * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};

        LocalTensor<T> otherLocal = otherBuf.AllocTensor<T>();
        DataCopyPad(otherLocal, otherGm[otherLocal_offset], copyParams, padParams);
        otherBuf.EnQue<T>(otherLocal);
        otherLocal = otherBuf.DeQue<T>();

        if constexpr (std::is_same<T, bfloat16_t>::value) {
            BinaryBroadcastFirstAxis(otherLocal.template ReinterpretCast<half>(), otherLocal.template ReinterpretCast<half>(), n_lines_per_iter, real_W);
        } else {
            BinaryBroadcastFirstAxis(otherLocal, otherLocal, n_lines_per_iter, real_W);
        }
        uint32_t currLine = 0;

        for (int32_t i = 0; i < smallLoopTimes; i++) {
            uint32_t iterSize = min((uint32_t)n_lines_per_iter, (uint32_t)(H - currLine)) * real_W;
            uint32_t half_iterSize = iterSize / 2 / 16 * 16;

            LocalTensor<T> inputLocal = inputBuf.AllocTensor<T>();
            uint32_t outputIdx = currLine * W + otherLocal_offset * H;
            uint16_t blockCount = iterSize / real_W;
            uint32_t blockLen = W * sizeof(T);
            DataCopyExtParams copyParams{blockCount, blockLen, 0, 0, 0};
            DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
            DataCopyPad(inputLocal, inputGm[outputIdx], copyParams, padParams);

            inputBuf.EnQue<T>(inputLocal);
            inputLocal = inputBuf.DeQue<T>();
            LocalTensor<T> outLocal = outBuf.AllocTensor<T>();
            if constexpr (std::is_same<T, float>::value) {
                Compute_iter(outLocal, inputLocal, otherLocal, iterSize);
            } else {
                LocalTensor<float> inputLocal_fp32 = tmpBuf.AllocTensor<float>();
                LocalTensor<float> otherLocal_fp32 = inputLocal_fp32[(iterSize + 7) / 8 * 8];
                LocalTensor<float> outLocal_fp32 = inputLocal.template ReinterpretCast<float>();
                Cast(inputLocal_fp32, inputLocal, RoundMode::CAST_NONE, iterSize);
                Cast(otherLocal_fp32, otherLocal, RoundMode::CAST_NONE, iterSize);
                Compute_iter(outLocal_fp32, inputLocal_fp32, otherLocal_fp32, half_iterSize);
                Cast(outLocal, outLocal_fp32, RoundMode::CAST_RINT, half_iterSize);
                Compute_iter(outLocal_fp32, inputLocal_fp32[half_iterSize], otherLocal_fp32[half_iterSize], iterSize - half_iterSize);
                Cast(outLocal[half_iterSize], outLocal_fp32, RoundMode::CAST_RINT, iterSize - half_iterSize);
                tmpBuf.FreeTensor<float>(inputLocal_fp32);
            }

            inputBuf.FreeTensor<T>(inputLocal);
            outBuf.EnQue<T>(outLocal);
            outLocal = outBuf.DeQue<T>();
            DataCopyExtParams storeParams{blockCount, blockLen, 0, 0, 0};
            DataCopyPad(outGm[outputIdx], outLocal, storeParams);
            outBuf.FreeTensor<T>(outLocal);
            currLine += n_lines_per_iter;
        }
        otherBuf.FreeTensor<T>(otherLocal);
    }
    __aicore__ inline void Process() {
        for (uint32_t i = 0; i < bigLoopTimes; ++i) {
            Process_iter(i * W);
        }
    }

private:
    TPipe *pipe;
    GlobalTensor<T> inputGm;
    GlobalTensor<T> otherGm;
    GlobalTensor<T> outGm;
    TQue<QuePosition::VECIN, 1> inputBuf;
    TQue<QuePosition::VECIN, 1> otherBuf;
    TQue<QuePosition::VECOUT, 1> outBuf;
    TQue<QuePosition::VECCALC, 1> tmpBuf;
    uint32_t size;
    uint32_t bigLoopTimes;
    uint32_t smallLoopTimes;
    uint32_t n_elements_per_iter;

    uint32_t totalSize;
    uint32_t inputSize;
    uint32_t otherSize;

    uint32_t *mmInputDims;
    uint32_t *mmOtherDims;
    uint32_t *mmOutputDims;
    int nOutputDims;
    uint32_t beginIndex;
    uint32_t max_size_for_broadcast;
    int D;
    int H;
    int W;
    int real_W;
    int n_lines_per_iter;
};
#endif // HYPOT_BROADCAST_3_H