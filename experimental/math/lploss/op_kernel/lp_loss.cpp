#include "lp_loss.h"
#include "lp_loss_tiling_key.h"

// 定义 Tiling Key 枚举，与头文件中的宏对应
enum class LpLossTilingKey : uint32_t {
    SCH_MODE_0 = LPLOSS_TPL_SCH_MODE_0,
    SCH_MODE_1 = LPLOSS_TPL_SCH_MODE_1,
};

// 使用模板函数定义核函数入口，schMode 用于区分不同的 Tiling 策略
template <uint32_t schMode>
__global__ __aicore__ void lp_loss(
    GM_ADDR predict, GM_ADDR label, GM_ADDR output, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(LpLossTilingData);
    GET_TILING_DATA_WITH_STRUCT(LpLossTilingData, tilingData, tiling);

    MyLpLoss::KernelLpLoss<float, float> op;

    op.Init(
        predict,
        label,
        output,
        tilingData.smallCoreDataNum,
        tilingData.bigCoreDataNum,
        tilingData.finalBigTileNum,
        tilingData.finalSmallTileNum,
        tilingData.tileDataNum,
        tilingData.smallTailDataNum,
        tilingData.bigTailDataNum,
        tilingData.tailBlockNum);

    op.Process();
}