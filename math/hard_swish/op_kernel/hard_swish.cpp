/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * HardSwish kernel implementation
 */

#include "hard_swish.h"
#include "arch32/hard_swish_tiling_struct.h"

using namespace HardSwishKernel;
using namespace AscendC;

extern "C" __global__ __aicore__ void hard_swish_kernel(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(HardSwishTilingData);
    GET_TILING_DATA_WITH_STRUCT(HardSwishTilingData, tilingData, tiling);
    
    KernelHardSwish op;
    op.Init(x, y, tilingData.totalLength, tilingData.tileDataNum, tilingData.tileNum);
    op.Process();
}

__aicore__ inline void KernelHardSwish::Init(GM_ADDR x, GM_ADDR y, uint64_t totalLength, uint64_t tileDataNum, uint64_t tileNum)
{
    this->totalLength = totalLength;
    this->tileDataNum = tileDataNum;
    this->tileNum = tileNum;
    this->tailDataNum = this->totalLength - (this->tileNum - 1) * this->tileDataNum;
    if (this->tailDataNum == 0 || this->tailDataNum > this->tileDataNum) {
        this->tailDataNum = this->tileDataNum;
    }
    
    xGm.SetGlobalBuffer((__gm__ DTYPE_X*)x, this->totalLength);
    yGm.SetGlobalBuffer((__gm__ DTYPE_X*)y, this->totalLength);

    pipe.InitBuffer(inQueueX, BUFFER_NUM, this->tileDataNum * sizeof(DTYPE_X));
    pipe.InitBuffer(outQueueY, BUFFER_NUM, this->tileDataNum * sizeof(DTYPE_X));
    pipe.InitBuffer(tmpBuf1, this->tileDataNum * sizeof(float));
    pipe.InitBuffer(tmpBuf2, this->tileDataNum * sizeof(float));
}

__aicore__ inline void KernelHardSwish::CopyIn(int32_t progress)
{
    LocalTensor<DTYPE_X> xLocal = inQueueX.AllocTensor<DTYPE_X>();
    DataCopy(xLocal, xGm[progress * this->tileDataNum], this->processDataNum);
    inQueueX.EnQue(xLocal);
}

__aicore__ inline void KernelHardSwish::Compute(int32_t progress)
{
    LocalTensor<DTYPE_X> xLocal = inQueueX.DeQue<DTYPE_X>();
    LocalTensor<DTYPE_X> yLocal = outQueueY.AllocTensor<DTYPE_X>();

    LocalTensor<float> xFp32 = tmpBuf1.Get<float>();
    LocalTensor<float> tmp1 = tmpBuf2.Get<float>();

    Cast(xFp32, xLocal, RoundMode::CAST_NONE, this->processDataNum);
    
    Adds(tmp1, xFp32, 3.0f, this->processDataNum);
    Maxs(tmp1, tmp1, 0.0f, this->processDataNum);
    Mins(tmp1, tmp1, 6.0f, this->processDataNum);
    Divs(tmp1, tmp1, 6.0f, this->processDataNum);
    Mul(tmp1, xFp32, tmp1, this->processDataNum);
    
    Cast(yLocal, tmp1, RoundMode::CAST_ROUND, this->processDataNum);

    outQueueY.EnQue<DTYPE_X>(yLocal);
    inQueueX.FreeTensor(xLocal);
}

__aicore__ inline void KernelHardSwish::CopyOut(int32_t progress)
{
    LocalTensor<DTYPE_X> yLocal = outQueueY.DeQue<DTYPE_X>();
    DataCopy(yGm[progress * this->tileDataNum], yLocal, this->processDataNum);
    outQueueY.FreeTensor(yLocal);
}

__aicore__ inline void KernelHardSwish::Process()
{
    int32_t loopCount = this->tileNum;
    if (loopCount <= 0) {
        return;
    }
    
    for (int32_t i = 0; i < loopCount; i++) {
        if (i < loopCount - 1) {
            this->processDataNum = this->tileDataNum;
        } else {
            this->processDataNum = this->tailDataNum;
        }
        
        CopyIn(i);
        Compute(i);
        CopyOut(i);
    }
}


