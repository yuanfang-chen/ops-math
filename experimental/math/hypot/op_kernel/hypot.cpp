#include "kernel_operator.h"
#include "hypot_sca.h"
#include "hypot_broadcast.h"
#include "hypot_broadcast_cols.h"
#include "hypot_broadcast_3.h"
#include "my_kernel.h"
using namespace AscendC;
constexpr uint32_t BufferNum = 1;
constexpr uint32_t BufferNum_spec = 1;
template <typename T, bool isBroadcast = false>
class KernelHypot {
public:
    __aicore__ inline KernelHypot() {}
    __aicore__ inline void Init(GM_ADDR input, GM_ADDR other, GM_ADDR out, uint32_t smallSize, uint32_t incSize, uint32_t formerNum, TPipe *pipeIn) {
        this->pipe = pipeIn;

        uint32_t srcBeginIndex = 0;
        if (GetBlockIdx() < formerNum) {
            this->size = smallSize + incSize;
            srcBeginIndex = this->size * GetBlockIdx();
        } else {
            this->size = smallSize;
            srcBeginIndex = this->size * GetBlockIdx() + formerNum * incSize;
        }
        inputGm.SetGlobalBuffer((__gm__ T *)input + srcBeginIndex, size);
        otherGm.SetGlobalBuffer((__gm__ T *)other + srcBeginIndex, size);
        outGm.SetGlobalBuffer((__gm__ T *)out + srcBeginIndex, size);
        if constexpr (std::is_same<T, float>::value) {
            uint32_t spaceSize = min((uint32_t)(size * sizeof(T)), (uint32_t)(63) * 1024 / BufferNum);
            this->n_elements_per_iter = spaceSize / sizeof(T);
            this->smallLoopTimes = (size + n_elements_per_iter - 1) / n_elements_per_iter;
            pipe->InitBuffer(inputBuf, BufferNum, spaceSize * 2);
            pipe->InitBuffer(outBuf, BufferNum, spaceSize + 32);
        } else {
            uint32_t spaceSize = min((uint32_t)(size * sizeof(T)), (uint32_t)(27) * 1024 / BufferNum);
            this->n_elements_per_iter = spaceSize / sizeof(T);
            this->smallLoopTimes = (size + n_elements_per_iter - 1) / n_elements_per_iter;
            pipe->InitBuffer(inputBuf, BufferNum, spaceSize * 2);
            pipe->InitBuffer(outBuf, BufferNum, spaceSize + 32);
            pipe->InitBuffer(tmpBuf, BufferNum, spaceSize * 4);
        }
    }
    __aicore__ inline void Init_Broadcast(GM_ADDR input, GM_ADDR other, GM_ADDR out, uint32_t smallSize, uint32_t incSize, uint32_t formerNum,
                                          uint32_t totalSize, uint32_t *mmInputDims, uint32_t *mmOtherDims, uint32_t *mmOutputDims, uint8_t nOutputDims,
                                          TPipe *pipeIn) {
        this->pipe = pipeIn;
        this->mmInputDims = mmInputDims;
        this->mmOtherDims = mmOtherDims;
        this->mmOutputDims = mmOutputDims;
        this->nOutputDims = nOutputDims;
        this->totalSize = totalSize;
        this->beginIndex = 0;
        if (GetBlockIdx() < formerNum) {
            this->size = smallSize + incSize;
            beginIndex = this->size * GetBlockIdx();
        } else {
            this->size = smallSize;
            beginIndex = this->size * GetBlockIdx() + formerNum * incSize;
        }
        this->inputSize = 1;
        this->otherSize = 1;
        for (int i = 0; i < nOutputDims; i++) {
            this->inputSize *= mmInputDims[i];
            this->otherSize *= mmOtherDims[i];
        }
        max_size_for_broadcast = 1;
        if (this->inputSize != this->totalSize) {
            max_size_for_broadcast = max(this->inputSize, max_size_for_broadcast);
        }
        if (this->otherSize != this->totalSize) {
            max_size_for_broadcast = max(this->otherSize, max_size_for_broadcast);
        }
        inputGm.SetGlobalBuffer((__gm__ T *)input, totalSize);
        otherGm.SetGlobalBuffer((__gm__ T *)other, totalSize);
        outGm.SetGlobalBuffer((__gm__ T *)out, totalSize);
        if constexpr (std::is_same<DTYPE_INPUT, float>::value) {
            uint32_t spaceSize = min((uint32_t)(size * sizeof(T)), (uint32_t)(192 / 8) * 1024 / BufferNum_spec);
            this->n_elements_per_iter = spaceSize / sizeof(T);
            this->smallLoopTimes = (size + n_elements_per_iter - 1) / n_elements_per_iter;
            // 广播张量最大个数：24K。
            //  tmpBuf最小 spaceSize*4
            pipe->InitBuffer(tmpBuf, BufferNum_spec, max((uint32_t)(spaceSize * 5), (uint32_t)(max_size_for_broadcast * sizeof(T) + spaceSize)));
            pipe->InitBuffer(inputBuf, BufferNum_spec, spaceSize * 2);
            pipe->InitBuffer(outBuf, BufferNum_spec, spaceSize);
        } else {
            uint32_t spaceSize = min((uint32_t)(size * sizeof(T)), (uint32_t)(192 / 12) * 1024 / BufferNum_spec);
            this->n_elements_per_iter = spaceSize / sizeof(T);
            this->smallLoopTimes = (size + n_elements_per_iter - 1) / n_elements_per_iter;
            // 广播张量最大个数：24K。
            //  tmpBuf最小 spaceSize*8
            pipe->InitBuffer(tmpBuf, BufferNum_spec, max((uint32_t)(spaceSize * 9), (uint32_t)(max_size_for_broadcast * sizeof(T) + spaceSize * 2)));
            pipe->InitBuffer(inputBuf, BufferNum_spec, spaceSize * 2);
            pipe->InitBuffer(outBuf, BufferNum_spec, spaceSize);
        }
    }
    // 会修改outputIdx的值
    __aicore__ inline void mapIndex(const LocalTensor<int> &inputIdx, const LocalTensor<int> &outputIdx, const LocalTensor<float> &tmpLocal, const int calCount,
                                    uint32_t *inputShape, uint32_t *outputShape, const int nDims) {
        LocalTensor<float> temp_float = tmpLocal;
        LocalTensor<float> tmpRemainingIdx_float = tmpLocal[calCount];

        LocalTensor<float> remainingIdx_float = outputIdx.template ReinterpretCast<float>();
        LocalTensor<float> inputIdx_float = inputIdx.template ReinterpretCast<float>();
        Cast(remainingIdx_float, outputIdx, RoundMode::CAST_NONE, calCount);

        Duplicate(inputIdx_float, (float)0.0, calCount);

        int stride = 1;// 输入张量的步长累积

        for (int dim = nDims - 1; dim >= 0; --dim) {// 从尾向头处理
            int intermediate = outputShape[dim]; // 将 uint32_t 转换为 int32_t
            float result = intermediate;   // 再将 int32_t 转换为 float
            Duplicate(temp_float, result, calCount);
            // 暂存一下remainingIdx_float
            Adds(tmpRemainingIdx_float, remainingIdx_float, (float)0.0, calCount);

            Div(remainingIdx_float, remainingIdx_float, temp_float, calCount);
            // 截断remainingIdx_float
            Cast(outputIdx, remainingIdx_float, RoundMode::CAST_FLOOR, calCount);
            Cast(remainingIdx_float, outputIdx, RoundMode::CAST_NONE, calCount);

            Mul(temp_float, remainingIdx_float, temp_float, calCount);

            Sub(temp_float, tmpRemainingIdx_float, temp_float, calCount);
            if (inputShape[dim] != 1) {
                Muls(temp_float, temp_float, (float)stride, calCount);
                Add(inputIdx_float, inputIdx_float, temp_float, calCount);
                stride *= inputShape[dim];
            }
        }
        Cast(inputIdx, inputIdx_float, RoundMode::CAST_RINT, calCount);
    }
    // tmpLocal大小至少为 iterSize *16 B
    // srcSize就必须小于等于 iterSize *12 B
    __aicore__ inline void CopyInBroadcast(const GlobalTensor<T> &srcGm, const LocalTensor<T> &inputLocal, const LocalTensor<uint8_t> &tmpLocal,
                                           uint32_t offset, uint32_t iterSize, uint32_t *inputShape, uint32_t *outputShape, const int nDims,
                                           const uint32_t srcSize) {
        LocalTensor<int> outputIdxTensor = (tmpLocal[iterSize * 8]).template ReinterpretCast<int>();
        // 不能被修改
        LocalTensor<int> inputIdxTensor =
            (tmpLocal[max(((uint32_t)(max_size_for_broadcast * sizeof(T) + 31u) / 32u * 32u), (uint32_t)(iterSize * 12u))]).template ReinterpretCast<int>();

        CreateVecIndex(outputIdxTensor, (int)offset, iterSize);
        mapIndex(inputIdxTensor, outputIdxTensor, tmpLocal.template ReinterpretCast<float>(), iterSize, inputShape, outputShape, nDims);
        // srcLocal最多分配 iterSize *12 B
        LocalTensor<T> srcLocal = tmpLocal.template ReinterpretCast<T>();

        uint16_t blockCount = 1;
        uint32_t blockLen = srcSize * sizeof(T);
        DataCopyExtParams copyParams{blockCount, blockLen, 0, 0, 0};
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        int32_t eventIDS_V_MTE2_0 = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE2));
        SetFlag<AscendC::HardEvent::V_MTE2>(eventIDS_V_MTE2_0);
        WaitFlag<AscendC::HardEvent::V_MTE2>(eventIDS_V_MTE2_0);

        DataCopyPad(srcLocal, srcGm, copyParams, padParams);

        int32_t eventIDS_MTE2_V_0 = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_V));
        SetFlag<AscendC::HardEvent::MTE2_V>(eventIDS_MTE2_V_0);
        WaitFlag<AscendC::HardEvent::MTE2_V>(eventIDS_MTE2_V_0);

        if constexpr (std::is_same<DTYPE_INPUT, float>::value) {
            ShiftLeft(inputIdxTensor, inputIdxTensor, 2, iterSize);
        } else {
            ShiftLeft(inputIdxTensor, inputIdxTensor, 1, iterSize);
        }
        Gather(inputLocal, srcLocal, inputIdxTensor.template ReinterpretCast<uint32_t>(), 0, iterSize);
    }
    __aicore__ inline void Process_iter(uint32_t offset, uint32_t iterSize) {
        LocalTensor<T> inputLocal = inputBuf.AllocTensor<T>();
        LocalTensor<T> otherLocal = inputLocal[iterSize];

        // 从全局内存读取数据到本地内存
        if constexpr (isBroadcast) {
            LocalTensor<uint8_t> tmpLocal = tmpBuf.AllocTensor<uint8_t>();
            if (inputSize != totalSize) {
                CopyInBroadcast(inputGm, inputLocal, tmpLocal, offset, iterSize, mmInputDims, mmOutputDims, nOutputDims, inputSize);
            } else {
                DataCopy(inputLocal, inputGm[offset], iterSize);
            }
            if (otherSize != totalSize) {
                CopyInBroadcast(otherGm, otherLocal, tmpLocal, offset, iterSize, mmOtherDims, mmOutputDims, nOutputDims, otherSize);
            } else {
                DataCopy(otherLocal, otherGm[offset], iterSize);
            }
            tmpBuf.FreeTensor<uint8_t>(tmpLocal);
        } else {
            DataCopy(inputLocal, inputGm[offset], iterSize);
            DataCopy(otherLocal, otherGm[offset], iterSize);
        }
        inputBuf.EnQue<T>(inputLocal);
        inputLocal = inputBuf.DeQue<T>();

        LocalTensor<T> outLocal = outBuf.AllocTensor<T>();
        if constexpr (isBroadcast) {
            PipeBarrier<PIPE_ALL>();
        }
        // 计算
        if constexpr (std::is_same<T, float>::value) {
            Compute_iter(outLocal, inputLocal, otherLocal, iterSize);
        } else {
            LocalTensor<float> inputLocal_fp32 = tmpBuf.AllocTensor<float>();
            LocalTensor<float> otherLocal_fp32 = inputLocal_fp32[iterSize];
            LocalTensor<float> outLocal_fp32 = inputLocal.template ReinterpretCast<float>();
            Cast(inputLocal_fp32, inputLocal, RoundMode::CAST_NONE, iterSize);
            Cast(otherLocal_fp32, otherLocal, RoundMode::CAST_NONE, iterSize);
            Compute_iter(outLocal_fp32, inputLocal_fp32, otherLocal_fp32, iterSize);
            tmpBuf.FreeTensor<float>(inputLocal_fp32);
            Cast(outLocal, outLocal_fp32, RoundMode::CAST_RINT, iterSize);
        }
        inputBuf.FreeTensor<T>(inputLocal);

        outBuf.EnQue<T>(outLocal);
        outLocal = outBuf.DeQue<T>();
        // 将结果写回全局内存
        DataCopy(outGm[offset], outLocal, iterSize);
        outBuf.FreeTensor<T>(outLocal);
    }
    __aicore__ inline void Process() {
        uint32_t blockBeginIndex = 0;
        for (uint32_t i = 0; i < smallLoopTimes - 1; ++i) {
            if constexpr (isBroadcast) {
                Process_iter(blockBeginIndex + beginIndex, n_elements_per_iter);
            } else {
                Process_iter(blockBeginIndex, n_elements_per_iter);
            }
            blockBeginIndex += n_elements_per_iter;
        }
        uint32_t iterSize = min(n_elements_per_iter, size - blockBeginIndex);
        if constexpr (isBroadcast) {
            Process_iter(blockBeginIndex + beginIndex, iterSize);
        } else {
            Process_iter(blockBeginIndex, iterSize);
        }
    }

private:
    TPipe *pipe;
    GlobalTensor<T> inputGm;
    GlobalTensor<T> otherGm;
    GlobalTensor<T> outGm;
    TQue<QuePosition::VECIN, 1> inputBuf;
    TQue<QuePosition::VECOUT, 1> outBuf;
    TQue<QuePosition::VECCALC, 1> tmpBuf;
    uint32_t size;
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
};
extern "C" __global__ __aicore__ void hypot(GM_ADDR input, GM_ADDR other, GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(tiling_data, tiling);
    TPipe pipe;
    if (TILING_KEY_IS(1)) {
        KernelHypot<DTYPE_INPUT, false> hypotOp;
        hypotOp.Init(input, other, out, tiling_data.smallSize, tiling_data.incSize, tiling_data.formerNum, &pipe);
        hypotOp.Process();
    } else if (TILING_KEY_IS(2)) {
        KernelHypot<DTYPE_INPUT, true> hypotOp;
        hypotOp.Init_Broadcast(input, other, out, tiling_data.smallSize, tiling_data.incSize, tiling_data.formerNum, tiling_data.totalSize,
                               tiling_data.mmInputDims, tiling_data.mmOtherDims, tiling_data.mmOutputDims, tiling_data.nOutputDims, &pipe);
        hypotOp.Process();
    } else if (TILING_KEY_IS(3)) {
        KernelHypot_sca<DTYPE_INPUT> hypotOp;
        hypotOp.Init(input, other, out, tiling_data.smallSize, tiling_data.incSize, tiling_data.formerNum, tiling_data.totalSize, tiling_data.mmInputDims,
                     tiling_data.mmOtherDims, tiling_data.mmOutputDims, tiling_data.nOutputDims, &pipe);
        hypotOp.Process();
    } else if (TILING_KEY_IS(4)) {
        KernelHypot_broadcast<DTYPE_INPUT> hypotOp;
        if (tiling_data.mmInputDims[0] == 1) {// input是需要广播的张量,调换一下位置
            hypotOp.Init(other, input, out, tiling_data.smallSize, tiling_data.incSize, tiling_data.formerNum, tiling_data.totalSize, tiling_data.mmOtherDims,
                         tiling_data.mmInputDims, tiling_data.mmOutputDims, tiling_data.nOutputDims, &pipe);
        } else {
            hypotOp.Init(input, other, out, tiling_data.smallSize, tiling_data.incSize, tiling_data.formerNum, tiling_data.totalSize, tiling_data.mmInputDims,
                         tiling_data.mmOtherDims, tiling_data.mmOutputDims, tiling_data.nOutputDims, &pipe);
        }
        hypotOp.Process();
    } else if (TILING_KEY_IS(5)) {
        KernelHypot_broadcast_cols<DTYPE_INPUT> hypotOp;
        if (tiling_data.mmInputDims[tiling_data.nOutputDims - 1] == 1) {// input是需要广播的张量,调换一下位置
            hypotOp.Init(other, input, out, tiling_data.smallSize, tiling_data.incSize, tiling_data.formerNum, tiling_data.totalSize, tiling_data.mmOtherDims,
                         tiling_data.mmInputDims, tiling_data.mmOutputDims, tiling_data.nOutputDims, &pipe);
        } else {
            hypotOp.Init(input, other, out, tiling_data.smallSize, tiling_data.incSize, tiling_data.formerNum, tiling_data.totalSize, tiling_data.mmInputDims,
                         tiling_data.mmOtherDims, tiling_data.mmOutputDims, tiling_data.nOutputDims, &pipe);
        }
        hypotOp.Process();
    } else if (TILING_KEY_IS(6)) {
        KernelHypot_broadcast_3<DTYPE_INPUT> hypotOp;
        if (tiling_data.mmInputDims[1] == 1) {// input是需要广播的张量,调换一下位置
            hypotOp.Init(other, input, out, tiling_data.smallSize, tiling_data.incSize, tiling_data.formerNum, tiling_data.totalSize, tiling_data.mmOtherDims,
                         tiling_data.mmInputDims, tiling_data.mmOutputDims, tiling_data.nOutputDims, &pipe);
        } else {
            hypotOp.Init(input, other, out, tiling_data.smallSize, tiling_data.incSize, tiling_data.formerNum, tiling_data.totalSize, tiling_data.mmInputDims,
                         tiling_data.mmOtherDims, tiling_data.mmOutputDims, tiling_data.nOutputDims, &pipe);
        }
        hypotOp.Process();
    }
}