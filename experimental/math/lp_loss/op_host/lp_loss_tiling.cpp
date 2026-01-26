#include "lp_loss_tiling.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "graph/utils/type_utils.h"
#include "../op_kernel/lp_loss_tiling_data.h"
#include "../op_kernel/lp_loss_tiling_key.h"
#include <cstring>

namespace optiling {

const uint32_t BLOCK_SIZE = 32;
const uint32_t SINGLE_BUFFER_NUM = 1;
const uint32_t DOUBLE_BUFFER_NUM = 2;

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

    // reduction 模式下为保证标量结果正确性，强制单核处理（避免多核原子写回的不确定性）
    if (reductionMode != 0) {
        coreNum = 1;
    }

    // 4. 内存容量估算
    uint32_t divFactor = (dtype == ge::DT_FLOAT) ? 32 : 28; 
    uint64_t maxDataNumPerCore = ubSize / divFactor;

    // 5. 计算分核策略
    uint64_t dataPerCore = (inputNum + coreNum - 1) / coreNum;
    
    uint64_t align = 32 / typeLength;
    if (align == 0) align = 1;
    dataPerCore = (dataPerCore + align - 1) / align * align;

    uint64_t tileDataNum = dataPerCore;
    if (tileDataNum > maxDataNumPerCore) {
        tileDataNum = maxDataNumPerCore;
        tileDataNum = (tileDataNum / align) * align;
    }

    // 6. 填充 TilingData
    tiling->coreNum = coreNum;
    tiling->smallCoreDataNum = dataPerCore;
    tiling->bigCoreDataNum = dataPerCore; 
    tiling->tileDataNum = tileDataNum;
    
    if (tileDataNum == 0) tileDataNum = 1; 
    uint64_t loopCount = (dataPerCore + tileDataNum - 1) / tileDataNum;
    
    tiling->finalBigTileNum = loopCount;
    tiling->finalSmallTileNum = loopCount;
    tiling->smallTailDataNum = dataPerCore - (loopCount - 1) * tileDataNum;
    tiling->bigTailDataNum = tiling->smallTailDataNum;
    tiling->tailBlockNum = 0;

    // 粗略估算 UB 需求，选择单/双 buffer，保持与 real_div 样例一致的调度分支
    uint64_t approxUbNeed = static_cast<uint64_t>(tileDataNum) * typeLength;
    // 两个输入 + 可选输出 + 中间 float 缓冲（约 3 倍输入大小）
    approxUbNeed = approxUbNeed * 2 + approxUbNeed + approxUbNeed * 3;
    uint32_t bufferNum = (approxUbNeed * DOUBLE_BUFFER_NUM <= ubSize) ? DOUBLE_BUFFER_NUM : SINGLE_BUFFER_NUM;
    tiling->bufferNum = bufferNum;

    context->SetBlockDim(coreNum);
    uint64_t tilingKey = (bufferNum == DOUBLE_BUFFER_NUM)
        ? GET_TPL_TILING_KEY(LPLOSS_TPL_SCH_MODE_0)
        : GET_TPL_TILING_KEY(LPLOSS_TPL_SCH_MODE_1);
    context->SetTilingKey(tilingKey);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForLpLoss([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(LpLoss).Tiling(TilingFunc).TilingParse<LpLossCompileInfo>(TilingParseForLpLoss);
} // namespace optiling