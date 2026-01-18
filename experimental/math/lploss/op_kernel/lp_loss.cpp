#include "lp_loss.h"

using namespace MyLpLoss; // 使用您的命名空间

extern "C" __global__ __aicore__ void lp_loss(GM_ADDR predict, GM_ADDR label, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(tiling_data, tiling);
    KernelLpLoss<float, float> op; // 假设 float，若需支持半精度需自行根据 TilingKey 判断
    
    op.Init(predict, label, y, 
            tiling_data.smallCoreDataNum,
            tiling_data.bigCoreDataNum,
            tiling_data.finalBigTileNum,
            tiling_data.finalSmallTileNum,
            tiling_data.tileDataNum,
            tiling_data.smallTailDataNum,
            tiling_data.bigTailDataNum,
            tiling_data.tailBlockNum);
            
    op.Process();
}