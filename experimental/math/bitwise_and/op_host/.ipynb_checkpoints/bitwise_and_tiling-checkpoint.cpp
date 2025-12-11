/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 */
/*!
 * \file bitwise_and_tiling.cpp
 * \brief BitwiseAnd tiling impl
 */

#include "log/log.h"
#include "util/math_util.h"
#include "tiling_base/tiling_util.h"
#include "tiling/platform/platform_ascendc.h"
#include "register/op_impl_registry.h"
#include "tiling_base/tiling_templates_registry.h"
#include "../op_kernel/bitwise_and_tiling_data.h"
#include "../op_kernel/bitwise_and_tiling_key.h"

namespace optiling {
using namespace Ops::Math::OpTiling;

#define BLOCK_SIZE 32U
#define UB_DATA_NUM_INT32 16U
#define UB_DATA_NUM_INT16_UINT16 8U
constexpr uint32_t RESERVED_UB_SIZE = 8 * 1024;
struct BitwiseAndCompileInfo {}; 

static ge::graphStatus TilingParseForBitwiseAnd([[maybe_unused]] gert::TilingParseContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context null"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context null"), return ge::GRAPH_FAILED);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    coreNum = ascendcPlatform.GetCoreNum();
    OP_CHECK_IF(coreNum <= 0 || ubSize <= 0, OP_LOGE(context, "invalid platform info"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context null"), return ge::GRAPH_FAILED);
    size_t* ws = context->GetWorkspaceSizes(1);
    ws[0] = platform_ascendc::PlatformAscendC(context->GetPlatformInfo()).GetLibApiWorkSpaceSize();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GetShapeAttrsInfo(gert::TilingContext* context, uint64_t ubSize, uint64_t& inputNum, uint64_t& inputBytes, 
                                 uint64_t& tileBlockNum, uint64_t& tileDataNum, uint64_t& inputLengthAlgin32)
{
    OP_CHECK_IF(context == nullptr || context->GetInputShape(0) == nullptr, OP_LOGE(context, "context/shape null"), return ge::GRAPH_FAILED);
    inputNum = context->GetInputShape(0)->GetStorageShape().GetShapeSize();    
    ge::DataType dtypeX = context->GetInputDesc(0)->GetDataType();
    ge::DataType dtypeY = context->GetInputDesc(1)->GetDataType();
    OP_CHECK_IF(dtypeX != dtypeY, OP_LOGE(context, "dtype not match"), return ge::GRAPH_FAILED);

    uint32_t typeLen = 0;
    ge::TypeUtils::GetDataTypeLength(dtypeX, typeLen);
    uint64_t inputLen = inputNum * typeLen;
    OP_CHECK_IF(inputNum == 0, OP_LOGE(context, "empty input"), return ge::GRAPH_FAILED);
    
    inputBytes = inputLen / inputNum;
    uint64_t ubDataNum = (typeLen == sizeof(int32_t)) ? UB_DATA_NUM_INT32 : UB_DATA_NUM_INT16_UINT16;
    tileBlockNum = (ubSize / BLOCK_SIZE) / ubDataNum;
    
    OP_CHECK_IF(inputBytes == 0, OP_LOGE(context, "invalid dtype"), return ge::GRAPH_FAILED);
    tileDataNum = (tileBlockNum * BLOCK_SIZE) / inputBytes;
    inputLengthAlgin32 = (((inputLen + BLOCK_SIZE - 1) / BLOCK_SIZE) * BLOCK_SIZE);
    return ge::GRAPH_SUCCESS;
}

// 核心修复：新增context入参
ge::graphStatus CalculateCoreBlockNums(gert::TilingContext* context, uint64_t inputLengthAlgin32, int64_t coreNum, 
                                      uint64_t tileBlockNum, uint64_t inputBytes, uint64_t tileDataNum,
                                      uint64_t& smallCoreDataNum, uint64_t& bigCoreDataNum, uint64_t& smallTailDataNum, 
                                      uint64_t& bigTailDataNum, uint64_t& finalSmallTileNum, uint64_t& finalBigTileNum, uint64_t& tailBlockNum)
{
    OP_CHECK_IF(BLOCK_SIZE == 0 || coreNum <= 0 || tileBlockNum == 0 || inputBytes == 0, 
                OP_LOGE(context, "invalid param"), return ge::GRAPH_FAILED);
    
    uint64_t everyCoreBlock = inputLengthAlgin32 / BLOCK_SIZE / coreNum;
    tailBlockNum = (inputLengthAlgin32 / BLOCK_SIZE) % coreNum;
    
    smallCoreDataNum = everyCoreBlock * BLOCK_SIZE / inputBytes;
    finalSmallTileNum = (everyCoreBlock % tileBlockNum) ? (everyCoreBlock/tileBlockNum +1) : (everyCoreBlock/tileBlockNum);
    smallTailDataNum = smallCoreDataNum - tileDataNum * finalSmallTileNum;
    smallTailDataNum = smallTailDataNum == 0 ? tileDataNum : smallTailDataNum;

    everyCoreBlock += 1;
    bigCoreDataNum = everyCoreBlock * BLOCK_SIZE / inputBytes;
    finalBigTileNum = (everyCoreBlock % tileBlockNum) ? (everyCoreBlock/tileBlockNum +1) : (everyCoreBlock/tileBlockNum);
    bigTailDataNum = bigCoreDataNum - tileDataNum * finalBigTileNum;
    bigTailDataNum = bigTailDataNum == 0 ? tileDataNum : bigTailDataNum;

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus BitwiseAndTilingFunc(gert::TilingContext* context)
{
    BitwiseAndTilingData* tiling = context->GetTilingData<BitwiseAndTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    memset_s(tiling, sizeof(BitwiseAndTilingData), 0, sizeof(BitwiseAndTilingData));
    
    // 平台信息
    uint64_t ubSize; int64_t coreNum;
    OP_CHECK_IF(GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS, OP_LOGE(context, "get platform err"), return ge::GRAPH_FAILED);
    
    // 形状信息
    uint64_t inputNum, inputBytes, tileBlockNum, tileDataNum, inputLenAlgin32;
    ubSize -= RESERVED_UB_SIZE;
    OP_CHECK_IF(GetShapeAttrsInfo(context, ubSize, inputNum, inputBytes, tileBlockNum, tileDataNum, inputLenAlgin32) != ge::GRAPH_SUCCESS, 
                OP_LOGE(context, "get shape err"), return ge::GRAPH_FAILED);

    // 调整核心数
    coreNum = (tileDataNum >= inputNum) ? 1 : (static_cast<uint64_t>(coreNum) < inputLenAlgin32/BLOCK_SIZE ? coreNum : inputLenAlgin32/BLOCK_SIZE);
    
    // 分块计算（传入context）
    uint64_t smallCoreDataNum, bigCoreDataNum, smallTailDataNum, bigTailDataNum, finalSmallTileNum, finalBigTileNum, tailBlockNum;
    OP_CHECK_IF(CalculateCoreBlockNums(context, inputLenAlgin32, coreNum, tileBlockNum, inputBytes, tileDataNum, 
                                      smallCoreDataNum, bigCoreDataNum, smallTailDataNum, bigTailDataNum, 
                                      finalSmallTileNum, finalBigTileNum, tailBlockNum) != ge::GRAPH_SUCCESS, 
                OP_LOGE(context, "calc block err"), return ge::GRAPH_FAILED);
    
    // 设置tiling数据
    tiling->smallCoreDataNum = smallCoreDataNum;
    tiling->bigCoreDataNum = bigCoreDataNum;
    tiling->tileDataNum = tileDataNum;
    tiling->smallTailDataNum = smallTailDataNum;
    tiling->bigTailDataNum = bigTailDataNum;
    tiling->finalSmallTileNum = finalSmallTileNum;
    tiling->finalBigTileNum = finalBigTileNum;
    tiling->tailBlockNum = tailBlockNum;

    // workspace + tiling key
    OP_CHECK_IF(GetWorkspaceSize(context) != ge::GRAPH_SUCCESS, OP_LOGE(context, "get ws err"), return ge::GRAPH_FAILED);
    context->SetTilingKey(GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_0));
    context->SetBlockDim(coreNum);
    
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(BitwiseAnd).Tiling(BitwiseAndTilingFunc).TilingParse<BitwiseAndCompileInfo>(TilingParseForBitwiseAnd);
} // namespace optiling