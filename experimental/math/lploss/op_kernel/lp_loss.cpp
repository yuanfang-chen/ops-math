#include "lp_loss.h"

extern "C" __global__ __aicore__ void lp_loss(GM_ADDR predict, GM_ADDR label, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(LpLossTilingData, tilingData);
    MyLpLoss::KernelLpLoss<DTYPE_PREDICT, DTYPE_Y> op;
    op.Init(predict, label, y, 
            tilingData.smallCoreDataNum, tilingData.bigCoreDataNum, 
            tilingData.finalBigTileNum, tilingData.finalSmallTileNum, 
            tilingData.tileDataNum, tilingData.smallTailDataNum, 
            tilingData.bigTailDataNum, tilingData.tailBlockNum);
    op.Process();
}