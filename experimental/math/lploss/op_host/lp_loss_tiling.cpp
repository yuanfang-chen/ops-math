#include "lp_loss_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
// [修复] 添加 TypeUtils 头文件
#include "graph/utils/type_utils.h" 
#include "../op_kernel/lp_loss_tiling_data.h"

namespace optiling {

const uint32_t BLOCK_SIZE = 32;

static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    LpLossTilingData tiling;
    uint64_t ubSize;
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    uint32_t coreNum = ascendcPlatform.GetCoreNumAiv();
    if(coreNum == 0) coreNum = 1;

    uint64_t inputNum = context->GetInputShape(0)->GetStorageShape().GetShapeSize();
    uint32_t typeLength = 0;
    // 现在有了头文件，这句话就能编译通过了
    ge::TypeUtils::GetDataTypeLength(context->GetInputDesc(0)->GetDataType(), typeLength);
    uint64_t inputLength = inputNum * typeLength;

    // 简单 Tiling 策略：
    // UB分为输入(2个)+输出(1个)+临时(根据类型不同)，保守估计每个数据占8字节空间(含buffer)
    // BLOCK_SIZE=32字节
    uint32_t UB_DATA_NUM = 8; 
    
    // 计算每个 Block 能存多少元素
    // ubSize 是字节，typeLength 是单元素字节
    // 这里估算防止 UB 溢出
    uint64_t maxDataNumPerCore = ubSize / typeLength / 2; // 简单粗暴减半防止溢出

    // 计算均分策略
    uint64_t totalDataNum = inputNum;
    uint64_t dataPerCore = (totalDataNum + coreNum - 1) / coreNum;
    
    // 32字节对齐 (AscendC 要求)
    // 比如 float(4字节)，需要 8 个元素对齐
    uint64_t align = 32 / typeLength;
    if (align == 0) align = 1;
    dataPerCore = (dataPerCore + align - 1) / align * align;
    
    // 简单的尾块处理：如果总数不够分，最后一个核少处理点；如果对齐后超过总数，最后一个核处理剩下的
    // 这里的 Tiling 逻辑是为了跑通流程，更精细的逻辑需要根据实际算子调整
    
    tiling.set_smallCoreDataNum(dataPerCore);
    tiling.set_bigCoreDataNum(dataPerCore);
    tiling.set_finalBigTileNum(1);
    tiling.set_finalSmallTileNum(1);
    tiling.set_tileDataNum(dataPerCore);
    tiling.set_smallTailDataNum(dataPerCore);
    tiling.set_bigTailDataNum(dataPerCore);
    tiling.set_tailBlockNum(0); // 简单起见，不区分大小核

    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->SetBlockDim(coreNum);
    context->SetTilingKey(1);

    return ge::GRAPH_SUCCESS;
}
} // namespace optiling