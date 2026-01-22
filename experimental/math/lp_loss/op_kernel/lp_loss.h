#ifndef LP_LOSS_H
#define LP_LOSS_H

#include "lp_loss_tiling_data.h"
#include "kernel_operator.h"
#include "lp_loss_tiling_key.h"

namespace MyLpLoss {
using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename TYPE_X, typename TYPE_Y>
class KernelLpLoss {
public:
    __aicore__ inline KernelLpLoss() {}
    
    __aicore__ inline void Init(GM_ADDR predict, GM_ADDR label, GM_ADDR y, 
                                uint64_t totalNum, uint32_t reduction,
                                uint64_t smallCoreDataNum, uint64_t bigCoreDataNum, 
                                uint64_t finalBigTileNum, uint64_t finalSmallTileNum, 
                                uint64_t tileDataNum, uint64_t smallTailDataNum, 
                                uint64_t bigTailDataNum, uint64_t tailBlockNum) {
        
        ASSERT(AscendC::GetBlockNum() != 0 && "block dim can not be zero!");
        this->reduction = reduction;
        this->totalNum = totalNum;

        uint64_t coreId = AscendC::GetBlockIdx();
        uint64_t globalBufferIndex = bigCoreDataNum * coreId;
        this->tileDataNum = tileDataNum;

        if (coreId < tailBlockNum) {
            this->coreDataNum = bigCoreDataNum;
            this->tileNum = finalBigTileNum;
            this->tailDataNum = bigTailDataNum;
        } else {
            this->coreDataNum = smallCoreDataNum;
            this->tileNum = finalSmallTileNum;
            this->tailDataNum = smallTailDataNum;
            globalBufferIndex -= (bigCoreDataNum - smallCoreDataNum) * (coreId - tailBlockNum);
        }

        // 边界保护
        uint64_t currentCoreStart = globalBufferIndex;
        if (currentCoreStart >= this->totalNum) {
            this->coreDataNum = 0;
        } else if (currentCoreStart + this->coreDataNum > this->totalNum) {
            this->coreDataNum = this->totalNum - currentCoreStart;
        }

        predictGm.SetGlobalBuffer((__gm__ TYPE_X*)predict + globalBufferIndex, this->coreDataNum);
        labelGm.SetGlobalBuffer((__gm__ TYPE_X*)label + globalBufferIndex, this->coreDataNum);
        
        if (this->reduction != 0) {
            // Reduction模式: 所有核结果累加到同一个地址，因此所有核共享 yGm[0]
            // 注意: 这里假设外部已将 y 内存清零 (aclrtMemset)
            yGm.SetGlobalBuffer((__gm__ TYPE_Y*)y, 1); 
            pipe.InitBuffer(reduceAccumBuf, sizeof(float));
            LocalTensor<float> accum = reduceAccumBuf.Get<float>();
            Duplicate(accum, float(0), 1);
        } else {
            yGm.SetGlobalBuffer((__gm__ TYPE_Y*)y + globalBufferIndex, this->coreDataNum);
        }

        pipe.InitBuffer(inQueuePredict, BUFFER_NUM, this->tileDataNum * sizeof(TYPE_X));
        pipe.InitBuffer(inQueueLabel, BUFFER_NUM, this->tileDataNum * sizeof(TYPE_X));
        
        if (this->reduction == 0) {
            pipe.InitBuffer(outQueueY, BUFFER_NUM, this->tileDataNum * sizeof(TYPE_Y));
        }
        
        // CalcBuffer 计算
        // FP32: 需要 2倍 float (predict_fp32, label_fp32 -> sub/abs原地复用)
        // FP16/BF16: 需要 4倍 float (predict_fp32, label_fp32, res_fp32, work_buf)
        if constexpr (!std::is_same_v<TYPE_X, float>) {
            pipe.InitBuffer(calcBuf, this->tileDataNum * sizeof(float) * 4); 
        } else {
            pipe.InitBuffer(calcBuf, this->tileDataNum * sizeof(float) * 2);
        }
    }

    __aicore__ inline void Process() {
        if (this->coreDataNum == 0) return;
        
        int32_t loopCount = this->tileNum;
        this->processDataNum = this->tileDataNum;
        
        for (int32_t i = 0; i < loopCount - 1; i++) {
            CopyIn(i);
            Compute(i);
            if (this->reduction == 0) CopyOut(i);
        }
        
        this->processDataNum = this->tailDataNum;
        if (this->processDataNum > 0) {
            CopyIn(loopCount - 1);
            Compute(loopCount - 1);
            if (this->reduction == 0) CopyOut(loopCount - 1);
        }

        if (this->reduction != 0) {
            GlobalReduction();
        }
    }

private:
    __aicore__ inline void CopyIn(int32_t progress) {
        LocalTensor<TYPE_X> predictLocal = inQueuePredict.AllocTensor<TYPE_X>();
        LocalTensor<TYPE_X> labelLocal = inQueueLabel.AllocTensor<TYPE_X>();
        DataCopy(predictLocal, predictGm[progress * this->tileDataNum], this->processDataNum);
        DataCopy(labelLocal, labelGm[progress * this->tileDataNum], this->processDataNum);
        inQueuePredict.EnQue(predictLocal);
        inQueueLabel.EnQue(labelLocal);
    }

    __aicore__ inline void Compute(int32_t progress) {
        LocalTensor<TYPE_X> predictLocal = inQueuePredict.DeQue<TYPE_X>();
        LocalTensor<TYPE_X> labelLocal = inQueueLabel.DeQue<TYPE_X>();
        
        LocalTensor<TYPE_Y> yLocal;
        if (this->reduction == 0) {
            yLocal = outQueueY.AllocTensor<TYPE_Y>();
        }

        LocalTensor<float> tmpBuffer = calcBuf.Get<float>();
        LocalTensor<float> floatRes; 
        
        if constexpr (!std::is_same_v<TYPE_X, float>) {
            LocalTensor<float> val1 = tmpBuffer;
            LocalTensor<float> val2 = tmpBuffer[this->tileDataNum];
            floatRes = tmpBuffer[this->tileDataNum * 2];
            
            Cast(val1, predictLocal, RoundMode::CAST_NONE, this->processDataNum);
            Cast(val2, labelLocal, RoundMode::CAST_NONE, this->processDataNum);
            Sub(floatRes, val1, val2, this->processDataNum);
            Abs(floatRes, floatRes, this->processDataNum);
        } else {
            floatRes = tmpBuffer;
            Sub(floatRes, predictLocal, labelLocal, this->processDataNum);
            Abs(floatRes, floatRes, this->processDataNum);
        }

        if (this->reduction != 0) {
            LocalTensor<float> accum = reduceAccumBuf.Get<float>();
            LocalTensor<float> workBuf;
            if constexpr (!std::is_same_v<TYPE_X, float>) {
                workBuf = tmpBuffer[this->tileDataNum * 3];
            } else {
                workBuf = tmpBuffer[this->tileDataNum];
            }
            
            ReduceSum(workBuf, floatRes, workBuf, this->processDataNum);
            Add(accum, accum, workBuf, 1);
        } else {
            if constexpr (!std::is_same_v<TYPE_X, float>) {
                 if constexpr (std::is_same_v<TYPE_X, half>) {
                     Cast(yLocal, floatRes, RoundMode::CAST_NONE, this->processDataNum);
                 } else { 
                     Cast(yLocal, floatRes, RoundMode::CAST_ROUND, this->processDataNum);
                 }
            } else {
                DataCopy(yLocal, floatRes, this->processDataNum);
            }
            outQueueY.EnQue<TYPE_Y>(yLocal);
        }

        inQueuePredict.FreeTensor(predictLocal);
        inQueueLabel.FreeTensor(labelLocal);
    }

    __aicore__ inline void CopyOut(int32_t progress) {
        LocalTensor<TYPE_Y> yLocal = outQueueY.DeQue<TYPE_Y>();
        DataCopy(yGm[progress * this->tileDataNum], yLocal, this->processDataNum);
        outQueueY.FreeTensor(yLocal);
    }

    __aicore__ inline void GlobalReduction() {
        LocalTensor<float> accum = reduceAccumBuf.Get<float>();
        
        if (this->reduction == 1) { // 1: mean
            const int64_t totalNumSigned = static_cast<int64_t>(this->totalNum);
            float scale = 1.0f / static_cast<float>(totalNumSigned);
            Muls(accum, accum, scale, 1);
        }

        LocalTensor<TYPE_Y> outVal;
        if constexpr (std::is_same_v<TYPE_Y, float>) {
            outVal = accum;
        } else {
            outVal = calcBuf.Get<TYPE_Y>(); 
            if constexpr (std::is_same_v<TYPE_X, half>) {
                Cast(outVal, accum, RoundMode::CAST_NONE, 1);
            } else {
                Cast(outVal, accum, RoundMode::CAST_ROUND, 1);
            }
        }

        SetAtomicAdd<TYPE_Y>();
        DataCopy(yGm[0], outVal, 1);
        SetAtomicNone();
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueuePredict, inQueueLabel;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueY;
    TBuf<QuePosition::VECCALC> calcBuf;
    TBuf<QuePosition::VECCALC> reduceAccumBuf; 

    GlobalTensor<TYPE_X> predictGm, labelGm;
    GlobalTensor<TYPE_Y> yGm;

    uint64_t coreDataNum;
    uint64_t tileNum;
    uint64_t tileDataNum;
    uint64_t tailDataNum;
    uint64_t processDataNum;
    uint64_t totalNum;
    uint32_t reduction;
};
} 
#endif