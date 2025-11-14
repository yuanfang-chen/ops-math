#include "kernel_operator.h"
// tensor num for each queue
constexpr int32_t BUFFER_NUM = 2;
template<typename TYPE_X, typename TYPE_Y, typename TYPE_Z> class KernelHardtanhGradCustom {
    using T = TYPE_X;
public:
    __aicore__ inline KernelHardtanhGradCustom() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, 
      float imin_val,
      float imax_val,
            uint32_t smallCoreDataNum,
                                uint32_t bigCoreDataNum, uint32_t finalBigTileNum, 
                                uint32_t finalSmallTileNum, uint32_t tileDataNum, 
                                uint32_t smallTailDataNum, uint32_t bigTailDataNum, 
                                uint32_t tailBlockNum) 
    {
        ASSERT(AscendC::GetBlockNum() != 0 && "block dim can not be zero!");
        uint32_t coreNum = AscendC::GetBlockIdx();
        uint32_t globalBufferIndex = bigCoreDataNum * AscendC::GetBlockIdx();
        this->tileDataNum = tileDataNum;
        this->min_val=imin_val;
        this->max_val=imax_val;

        if (coreNum < tailBlockNum) { 
          this->coreDataNum = bigCoreDataNum;
          this->tileNum = finalBigTileNum;
          this->tailDataNum = bigTailDataNum;
        }
        else { 
          this->coreDataNum = smallCoreDataNum;
          this->tileNum = finalSmallTileNum;
          this->tailDataNum = smallTailDataNum;
          globalBufferIndex -= (bigCoreDataNum - smallCoreDataNum) * (AscendC::GetBlockIdx() - tailBlockNum);
        }
        xGm.SetGlobalBuffer((__gm__ TYPE_X*)x + globalBufferIndex, this->coreDataNum);
        yGm.SetGlobalBuffer((__gm__ TYPE_Y*)y + globalBufferIndex, this->coreDataNum);
        zGm.SetGlobalBuffer((__gm__ TYPE_Z*)z + globalBufferIndex, this->coreDataNum);
        pipe.InitBuffer(inQueueX, BUFFER_NUM, this->tileDataNum * sizeof(TYPE_X));
        pipe.InitBuffer(inQueueY, BUFFER_NUM, this->tileDataNum * sizeof(TYPE_Y));
        pipe.InitBuffer(outQueueZ, BUFFER_NUM, this->tileDataNum * sizeof(TYPE_Z));
        pipe.InitBuffer(tmp1, this->tileDataNum * sizeof(half));
        pipe.InitBuffer(tmp2, this->tileDataNum * sizeof(half));
        pipe.InitBuffer(bufMin,    tileDataNum * sizeof(half));
        pipe.InitBuffer(bufMax,    tileDataNum * sizeof(half));
    }
    __aicore__ inline void Process()
    {
        DuplicateMinMax();
        int32_t loopCount = this->tileNum;
        this->processDataNum = this->tileDataNum;
        for (int32_t i = 0; i < loopCount; i++) {
            if (i == this->tileNum - 1) {
              this->processDataNum = this->tailDataNum;
            }
            CopyIn(i);
            Compute(i);
            CopyOut(i);
        }
    }

private:
    __aicore__ inline void DuplicateMinMax()
    {
        AscendC::LocalTensor<half> minLocal = bufMin.Get<half>();
        AscendC::LocalTensor<half> maxLocal = bufMax.Get<half>();
        AscendC::Duplicate(minLocal, (half)min_val, tileDataNum);
        AscendC::Duplicate(maxLocal, (half)max_val, tileDataNum);
    }


    __aicore__ inline void CopyIn(int32_t progress)
    {
      AscendC::LocalTensor<TYPE_X> xLocal = inQueueX.AllocTensor<TYPE_X>();
      AscendC::LocalTensor<TYPE_Y> yLocal = inQueueY.AllocTensor<TYPE_Y>();
      AscendC::DataCopy(xLocal, xGm[progress * this->tileDataNum], this->processDataNum);
      AscendC::DataCopy(yLocal, yGm[progress * this->tileDataNum], this->processDataNum);
      inQueueX.EnQue(xLocal);
      inQueueY.EnQue(yLocal);
    }
    __aicore__ inline void Compute(int32_t progress)
    {
      AscendC::LocalTensor<TYPE_X> xLocal = inQueueX.DeQue<TYPE_X>();
      AscendC::LocalTensor<TYPE_Y> yLocal = inQueueY.DeQue<TYPE_Y>();
      AscendC::LocalTensor<TYPE_Z> zLocal = outQueueZ.AllocTensor<TYPE_Z>();
      if constexpr (std::is_same_v<T, int8_t>) {
            auto xHalf = tmp1.Get<half>();
            auto yHalf = tmp2.Get<half>();
            AscendC::Cast(xHalf, xLocal, AscendC::RoundMode::CAST_NONE, processDataNum);
            AscendC::Cast(yHalf, yLocal, AscendC::RoundMode::CAST_NONE, processDataNum);

            /* 取事先广播好的 min/max 常量 */
            AscendC::LocalTensor<half> minLocal = bufMin.Get<half>();
            AscendC::LocalTensor<half> maxLocal = bufMax.Get<half>();

            /*  mask = (x >= min) && (x <= max)   */
           // AscendC::LocalTensor<uint8_t> maskVec;
            //maskVec = AscendC::LocalTensor<uint8_t>(AscendC::GetWorkTensor());
            //AscendC::Compare(maskVec, xHalf, minLocal,AscendC::CMP_GE, processDataNum);
            //AscendC::Compare(maskVec, xHalf, maxLocal,AscendC::CMP_LE, processDataNum, maskVec);

            /*  z = mask ? y : 0   */
            //AscendC::LocalTensor<half> zeroVec;
            //zeroVec = AscendC::LocalTensor<half>(AscendC::GetWorkTensor());
            //AscendC::Duplicate(zeroVec, (half)0.0f, processDataNum);
            //AscendC::Select(xHalf, maskVec, yHalf, zeroVec, processDataNum);

            /* ---------- 量化回 int8 ---------- */
            AscendC::Cast(xHalf.ReinterpretCast<int16_t>(), xHalf,
                          AscendC::RoundMode::CAST_RINT, processDataNum);
            AscendC::ShiftLeft(xHalf.ReinterpretCast<int16_t>(),
                               xHalf.ReinterpretCast<int16_t>(),
                               int16_t(8), processDataNum);
            AscendC::ShiftRight(xHalf.ReinterpretCast<int16_t>(),
                                xHalf.ReinterpretCast<int16_t>(),
                                int16_t(8), processDataNum);
            AscendC::Cast(xHalf, xHalf.ReinterpretCast<int16_t>(),
                          AscendC::RoundMode::CAST_NONE, processDataNum);
            AscendC::Cast(zLocal, xHalf,
                          AscendC::RoundMode::CAST_NONE, processDataNum);
      }
      else {
        //AscendC::Add(zLocal, xLocal, yLocal, this->processDataNum);
      }
      outQueueZ.EnQue<TYPE_Z>(zLocal);
      inQueueX.FreeTensor(xLocal);
      inQueueY.FreeTensor(yLocal);
    }
    __aicore__ inline void CopyOut(int32_t progress)
    {
      AscendC::LocalTensor<TYPE_Z> zLocal = outQueueZ.DeQue<TYPE_Z>();  
      AscendC::DataCopy(zGm[progress * this->tileDataNum], zLocal, this->processDataNum);
      outQueueZ.FreeTensor(zLocal);
    }

private:
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> inQueueX, inQueueY;
    AscendC::TQue<AscendC::QuePosition::VECOUT, BUFFER_NUM> outQueueZ;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> tmp1, tmp2;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> bufMin, bufMax;  // 新增

    AscendC::GlobalTensor<TYPE_X> xGm;
    AscendC::GlobalTensor<TYPE_Y> yGm;
    AscendC::GlobalTensor<TYPE_Z> zGm;


    uint32_t coreDataNum;
    uint32_t tileNum;
    uint32_t tileDataNum;
    uint32_t tailDataNum;
    uint32_t processDataNum;
    float min_val;
    float max_val;
};

extern "C" __global__ __aicore__ void hardtanh_grad_custom(
    GM_ADDR result, 
    GM_ADDR grad, 
    GM_ADDR y, 
    GM_ADDR workspace, 
    GM_ADDR tiling) {
    GET_TILING_DATA(tiling_data, tiling);
    KernelHardtanhGradCustom<DTYPE_RESULT, DTYPE_GRAD, DTYPE_Y> op;
    op.Init(
        result, grad, y, 
        tiling_data.min_val,
        tiling_data.max_val,
        tiling_data.smallCoreDataNum, 
            tiling_data.bigCoreDataNum, tiling_data.finalBigTileNum, 
            tiling_data.finalSmallTileNum, tiling_data.tileDataNum, 
            tiling_data.smallTailDataNum, tiling_data.bigTailDataNum, 
            tiling_data.tailBlockNum
    );  
    op.Process();
    
    
    
    
    
    
    // TODO: user kernel impl
}