#include "lp_loss_tiling.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "graph/utils/type_utils.h"
#include "../op_kernel/lp_loss_tiling_data.h"
#include "../op_kernel/lp_loss_tiling_key.h"
#include <cstring>

namespace optiling {

const uint32_t BLOCK_SIZE = 32;

static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    auto tiling = context->GetTilingData<LpLossTilingData>();
    if (tiling == nullptr) {
        return ge::GRAPH_FAILED;
    }

    // 1. 获取 reduction 属性
    uint32_t reductionMode = 1; // 默认 mean
    auto attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const char* reductionStr = attrs->GetStr(1); // reduction is index 1
        if (reductionStr != nullptr) {
            if (strcmp(reductionStr, "none") == 0) reductionMode = 0;
            else if (strcmp(reductionStr, "mean") == 0) reductionMode = 1;
            else if (strcmp(reductionStr, "sum") == 0) reductionMode = 2;
        }
    }
    tiling->reduction = reductionMode;

    // 2. 获取平台信息
    uint64_t ubSize;
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    uint32_t coreNum = ascendcPlatform.GetCoreNumAiv();
    if (coreNum == 0) coreNum = 1;

    // 3. 获取输入形状信息
    uint64_t inputNum = context->GetInputShape(0)->GetStorageShape().GetShapeSize();
    tiling->totalNum = inputNum;
    
    ge::DataType dtype = context->GetInputDesc(0)->GetDataType();
    uint32_t typeLength = 0;
    ge::TypeUtils::GetDataTypeLength(dtype, typeLength);
    if (typeLength == 0) return ge::GRAPH_FAILED;

    // 4. [关键修正] 内存容量估算
    // Float32: Input(4)*2 + Label(4)*2 + Out(4)*2 + Calc(8) = 32 Bytes
    // Float16: Input(2)*2 + Label(2)*2 + Out(2)*2 + Calc(16) = 28 Bytes
    // 使用安全的除数因子防止溢出
    uint32_t divFactor = (dtype == ge::DT_FLOAT) ? 32 : 28; 
    
    // 如果是 reduction 模式，不需要 Output Queue (节省 Out(type)*2 的空间)，可以适当放宽，
    // 但为了逻辑简单且安全，统一使用最大占用量计算。
    uint64_t maxDataNumPerCore = ubSize / divFactor;

    // 5. 计算分核策略
    uint64_t dataPerCore = (inputNum + coreNum - 1) / coreNum;
    
    // 32字节对齐
    uint64_t align = 32 / typeLength;
    if (align == 0) align = 1;
    dataPerCore = (dataPerCore + align - 1) / align * align;

    // 限制单核最大处理量 (防止 UB 溢出)
    uint64_t tileDataNum = dataPerCore;
    if (tileDataNum > maxDataNumPerCore) {
        tileDataNum = maxDataNumPerCore;
        // 重新对齐
        tileDataNum = (tileDataNum / align) * align;
    }

    // 6. 填充 TilingData
    tiling->coreNum = coreNum;
    tiling->smallCoreDataNum = dataPerCore;
    tiling->bigCoreDataNum = dataPerCore; 
    tiling->tileDataNum = tileDataNum;
    
    // 计算循环次数
    if (tileDataNum == 0) tileDataNum = 1; 
    uint64_t loopCount = (dataPerCore + tileDataNum - 1) / tileDataNum;
    
    tiling->finalBigTileNum = loopCount;
    tiling->finalSmallTileNum = loopCount;
    tiling->smallTailDataNum = dataPerCore - (loopCount - 1) * tileDataNum;
    tiling->bigTailDataNum = tiling->smallTailDataNum;
    tiling->tailBlockNum = 0;

    context->SetBlockDim(coreNum);
    context->SetTilingKey(GET_TPL_TILING_KEY(LPLOSS_TPL_SCH_MODE_1));

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForLpLoss([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(LpLoss).Tiling(TilingFunc).TilingParse<LpLossCompileInfo>(TilingParseForLpLoss);
} // namespace optiling