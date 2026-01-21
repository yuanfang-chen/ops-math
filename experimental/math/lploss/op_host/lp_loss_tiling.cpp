#include "lp_loss_tiling.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "graph/utils/type_utils.h"
#include "../op_kernel/lp_loss_tiling_data.h"
// [新增] 引入 Tiling Key 头文件
#include "../op_kernel/lp_loss_tiling_key.h"

namespace optiling {

const uint32_t BLOCK_SIZE = 32;

static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    auto tiling = context->GetTilingData<LpLossTilingData>();
    if (tiling == nullptr) {
        return ge::GRAPH_FAILED;
    }

    uint64_t ubSize;
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    uint32_t coreNum = ascendcPlatform.GetCoreNumAiv();
    if (coreNum == 0) {
        coreNum = 1;
    }

    uint64_t inputNum = context->GetInputShape(0)->GetStorageShape().GetShapeSize();
    uint32_t typeLength = 0;
    ge::TypeUtils::GetDataTypeLength(context->GetInputDesc(0)->GetDataType(), typeLength);
    if (typeLength == 0) {
        return ge::GRAPH_FAILED;
    }

    // 最大可容纳元素数，防止 UB 溢出
    uint64_t maxDataNumPerCore = ubSize / typeLength / 2;

    // 计算均分策略
    uint64_t dataPerCore = (inputNum + coreNum - 1) / coreNum;

    // 32字节对齐 (AscendC 要求)
    uint64_t align = 32 / typeLength;
    if (align == 0) {
        align = 1;
    }
    dataPerCore = (dataPerCore + align - 1) / align * align;

    // 确保不超过 UB 估算容量
    if (dataPerCore > maxDataNumPerCore && maxDataNumPerCore > 0) {
        dataPerCore = maxDataNumPerCore;
    }

    tiling->totalNum = inputNum;
    tiling->coreNum = coreNum;
    tiling->smallCoreDataNum = dataPerCore;
    tiling->bigCoreDataNum = dataPerCore;
    tiling->finalBigTileNum = 1;
    tiling->finalSmallTileNum = 1;
    tiling->tileDataNum = dataPerCore;
    tiling->smallTailDataNum = dataPerCore;
    tiling->bigTailDataNum = dataPerCore;
    tiling->tailBlockNum = 0; // 简单起见，不区分大小核

    context->SetBlockDim(coreNum);

    // [修改] 使用宏设置 TilingKey，对标 sqrt
    // 使用模式 1 (对应 LPLOSS_TPL_SCH_MODE_1) 以匹配原代码逻辑
    context->SetTilingKey(GET_TPL_TILING_KEY(LPLOSS_TPL_SCH_MODE_1));

    return ge::GRAPH_SUCCESS;
}
static ge::graphStatus TilingParseForLpLoss([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(LpLoss).Tiling(TilingFunc).TilingParse<LpLossCompileInfo>(TilingParseForLpLoss);
} // namespace optiling