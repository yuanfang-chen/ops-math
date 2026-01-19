#include "lp_loss.h"

// 确保使用 optiling 命名空间
using namespace optiling;

extern "C" __global__ __aicore__ void lp_loss(GM_ADDR predict, GM_ADDR label, GM_ADDR output, GM_ADDR workspace, GM_ADDR tiling) {
    // 1. 获取 Tiling 数据
    GET_TILING_DATA(tiling_data, tiling);
    
    // 2. 初始化算子类
    // 注意：这里必须使用 get_xxx() 方法来获取 Tiling 参数
    MyLpLoss::KernelLpLoss<float, float> op;
    
    op.Init(predict, label, output, 
            tiling_data.get_totalNum(), 
            tiling_data.get_tileDataNum(), 
            tiling_data.get_smallCoreDataNum(), // [修正] 使用 get_ 方法
            tiling_data.get_bigCoreDataNum(),   // [修正]
            tiling_data.get_finalBigTileNum(),  // [修正]
            tiling_data.get_finalSmallTileNum(),// [修正]
            tiling_data.get_tileDataNum(),      // [修正]
            tiling_data.get_smallTailDataNum(), // [修正]
            tiling_data.get_bigTailDataNum(),   // [修正]
            tiling_data.get_tailBlockNum()      // [修正]
            );
            
    // 3. 执行计算
    op.Process();
}