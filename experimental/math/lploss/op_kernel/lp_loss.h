#ifndef LP_LOSS_H
#define LP_LOSS_H

// [关键修复] 必须先引用 TilingData，再引用 KernelOperator
#include "lp_loss_tiling_data.h"
#include "kernel_operator.h"
// 【关键修改】新增引用
#include "lp_loss_tiling_key.h"

namespace MyLpLoss {
using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename TYPE_X, typename TYPE_Y>
class KernelLpLoss {
public:
    __aicore__ inline KernelLpLoss() {}
    
    // 初始化函数保持您原本的复杂分块逻辑
    __aicore__ inline void Init(GM_ADDR predict, GM_ADDR label, GM_ADDR y, 
                                uint64_t smallCoreDataNum, uint64_t bigCoreDataNum, 
                                uint64_t finalBigTileNum, uint64_t finalSmallTileNum, 
                                uint64_t tileDataNum, uint64_t smallTailDataNum, 
                                uint64_t bigTailDataNum, uint64_t tailBlockNum) {
        
        ASSERT(AscendC::GetBlockNum() != 0 && "block dim can not be zero!");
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

        predictGm.SetGlobalBuffer((__gm__ TYPE_X*)predict + globalBufferIndex, this->coreDataNum);
        labelGm.SetGlobalBuffer((__gm__ TYPE_X*)label + globalBufferIndex, this->coreDataNum);
        yGm.SetGlobalBuffer((__gm__ TYPE_Y*)y + globalBufferIndex, this->coreDataNum);

        pipe.InitBuffer(inQueuePredict, BUFFER_NUM, this->tileDataNum * sizeof(TYPE_X));
        pipe.InitBuffer(inQueueLabel, BUFFER_NUM, this->tileDataNum * sizeof(TYPE_X));
        pipe.InitBuffer(outQueueY, BUFFER_NUM, this->tileDataNum * sizeof(TYPE_Y));
        
        if constexpr (!std::is_same_v<TYPE_X, float>) {
            pipe.InitBuffer(calcBuf, this->tileDataNum * sizeof(float) * 3);
        }
    }

    __aicore__ inline void Process() {
        int32_t loopCount = this->tileNum;
        this->processDataNum = this->tileDataNum;
        for (int32_t i = 0; i < loopCount - 1; i++) {
            CopyIn(i);
            Compute(i);
            CopyOut(i);
        }
        this->processDataNum = this->tailDataNum;
        if (this->processDataNum > 0) {
            CopyIn(loopCount - 1);
            Compute(loopCount - 1);
            CopyOut(loopCount - 1);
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
        LocalTensor<TYPE_Y> yLocal = outQueueY.AllocTensor<TYPE_Y>();

        if constexpr (!std::is_same_v<TYPE_X, float>) {
            LocalTensor<float> tmpBuffer = calcBuf.Get<float>();
            LocalTensor<float> tmpPredict = tmpBuffer; 
            LocalTensor<float> tmpLabel = tmpBuffer[this->tileDataNum];
            LocalTensor<float> tmpRes = tmpBuffer[this->tileDataNum * 2];

            Cast(tmpPredict, predictLocal, RoundMode::CAST_NONE, this->processDataNum);
            Cast(tmpLabel, labelLocal, RoundMode::CAST_NONE, this->processDataNum);
            Sub(tmpRes, tmpPredict, tmpLabel, this->processDataNum);
            Abs(tmpRes, tmpRes, this->processDataNum);
            
            if constexpr (std::is_same_v<TYPE_X, half>) {
                 Cast(yLocal, tmpRes, RoundMode::CAST_CEIL, this->processDataNum);
            } else { 
                 Cast(yLocal, tmpRes, RoundMode::CAST_ROUND, this->processDataNum);
            }
        } else {
            Sub(yLocal, predictLocal, labelLocal, this->processDataNum);
            Abs(yLocal, yLocal, this->processDataNum);
        }

        outQueueY.EnQue<TYPE_Y>(yLocal);
        inQueuePredict.FreeTensor(predictLocal);
        inQueueLabel.FreeTensor(labelLocal);
    }

    __aicore__ inline void CopyOut(int32_t progress) {
        LocalTensor<TYPE_Y> yLocal = outQueueY.DeQue<TYPE_Y>();
        DataCopy(yGm[progress * this->tileDataNum], yLocal, this->processDataNum);
        outQueueY.FreeTensor(yLocal);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueuePredict, inQueueLabel;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueY;
    TBuf<QuePosition::VECCALC> calcBuf;
    GlobalTensor<TYPE_X> predictGm, labelGm;
    GlobalTensor<TYPE_Y> yGm;
    uint64_t coreDataNum;
    uint64_t tileNum;
    uint64_t tileDataNum;
    uint64_t tailDataNum;
    uint64_t processDataNum;
};
} 
#endif