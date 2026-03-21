/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file rsqrt_grad_tiling.cpp
 * \brief
 */

#include "log/log.h"
#include "util/math_util.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "../op_kernel/rsqrt_grad_tiling_data.h"
#include "../op_kernel/rsqrt_grad_tiling_key.h"
#include "util/platform_util.h"

namespace optiling {

    #define UB_DATA_NUM_HALF 10U
    #define UB_DATA_NUM_INT8 22U
    #define UB_DATA_NUM_INT32 6U
    #define UB_DATA_NUM_FLOAT 6U
    struct RsqrtGradCompileInfo {};
    
//workspace定义必须在前
static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    size_t usrSize = 0;
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint64_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t* currentWorkspace = context->GetWorkspaceSizes(
        1); // 通过框架获取workspace的指针，GetWorkspaceSizes入参为所需workspace的块数。当前限制使用一块。
    currentWorkspace[0] = usrSize + sysWorkspaceSize;
    return ge::GRAPH_SUCCESS;

}
// tiling 分发入口
static ge::graphStatus RsqrtGradTilingFunc(gert::TilingContext* context)
{

    RsqrtGradTilingData* tiling = context->GetTilingData<RsqrtGradTilingData>();
    //这里通过context是获取不到真实值的哈，获取的永远是指针
    OP_CHECK_NULL_WITH_CONTEXT(context,tiling);
    OP_CHECK_IF(
        memset_s(tiling, sizeof(RsqrtGradTilingData), 0, sizeof(RsqrtGradTilingData)) != EOK,
        OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);

    //获取硬件状态信息
    uint64_t ubSize;
    uint64_t BLOCK_SIZE = Ops::Base::GetUbBlockSize(context);
    auto PlatformInfo =platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    PlatformInfo.GetCoreMemSize(platform_ascendc::CoreMemType::UB,ubSize);
    auto coreNum=PlatformInfo.GetCoreNum();
    OP_CHECK_IF(ubSize<=0, OP_LOGE(context, "ubSize error"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(coreNum<=0,OP_LOGE(context,"coreNum error"),return ge::GRAPH_FAILED);
    OP_CHECK_IF(BLOCK_SIZE<=0, OP_LOGE(context, "BLOCK_SIZE error"), return ge::GRAPH_FAILED);

    //获取输入信息
    auto inputShapePtr = context->GetInputShape(0);
    uint64_t inputNum=inputShapePtr->GetStorageShape().GetShapeSize();
    uint32_t typeLength=0;
    ge::DataType dataType = context->GetInputDesc(0)->GetDataType();
    ge::TypeUtils::GetDataTypeLength(dataType,typeLength);

    int32_t ubDataNumber;
    if (dataType == ge::DT_FLOAT16 || dataType ==ge::DT_BF16)
    {
        ubDataNumber = UB_DATA_NUM_HALF;
    }
    else if(dataType == ge::DT_INT8)
    {
        ubDataNumber = UB_DATA_NUM_INT8;
    }
    else if(dataType == ge::DT_INT32)
    {
        ubDataNumber = UB_DATA_NUM_INT32;
    }
    else{
        ubDataNumber = UB_DATA_NUM_FLOAT;
    }

    OP_CHECK_IF(ubDataNumber == 0,OP_LOGE(context,"ubDataNumber is 0"),return ge::GRAPH_FAILED);
    OP_CHECK_IF(typeLength == 0, OP_LOGE(context, "typeLength is 0"), return ge::GRAPH_FAILED);
    uint64_t tileBlockNum=(ubSize/BLOCK_SIZE)/ubDataNumber;
    uint64_t tileDataNum=(tileBlockNum*BLOCK_SIZE)/typeLength;

    uint64_t totalLength=inputNum * typeLength;
    uint64_t inputLengthAlgin32 =((totalLength+BLOCK_SIZE-1)/BLOCK_SIZE)*BLOCK_SIZE;
    uint64_t totalBlockNum =inputLengthAlgin32/BLOCK_SIZE;

    if(inputNum<=tileDataNum)
    {
        coreNum=1;
    }
    else
    {
        coreNum = (static_cast<uint64_t>(coreNum)<totalBlockNum)?coreNum:totalBlockNum;
    }
    uint64_t everyCoreInputBlockNum =totalBlockNum/coreNum;
    uint64_t tailBlockNum=totalBlockNum%coreNum;

    OP_CHECK_IF(tileBlockNum == 0,OP_LOGE(context,"tileBlockNum is 0"),return ge::GRAPH_FAILED);
    uint64_t smallTileNum = everyCoreInputBlockNum / tileBlockNum;
    uint64_t smallCoreDataNum = (everyCoreInputBlockNum * BLOCK_SIZE)/typeLength;
    uint64_t finalsmallTileNum=(smallCoreDataNum%tileDataNum==0)?smallTileNum:smallTileNum+1;
    uint64_t smallTailDataNum=smallCoreDataNum-smallTileNum*tileDataNum;
    smallTailDataNum = (smallTailDataNum == 0) ? tileDataNum : smallTailDataNum;//注意这一点

    uint64_t bigCoreInputBlockNum=(totalBlockNum%coreNum==0)?everyCoreInputBlockNum:everyCoreInputBlockNum+1;
    uint64_t bigTileNum=bigCoreInputBlockNum/tileBlockNum;
    uint64_t bigCoreDataNum=(bigCoreInputBlockNum*BLOCK_SIZE)/typeLength;
    uint64_t finalbigTileNum=(bigCoreDataNum%tileDataNum==0)?bigTileNum:bigTileNum+1;
    uint64_t bigTailDataNum = bigCoreDataNum-bigTileNum*tileDataNum;
    bigTailDataNum=(bigTailDataNum==0)?tileDataNum:bigTailDataNum;


    tiling->smallCoreDataNum = static_cast<uint64_t>(smallCoreDataNum);
    tiling->bigCoreDataNum = static_cast<uint64_t>(bigCoreDataNum);
    tiling->tileDataNum = static_cast<uint64_t>(tileDataNum);
    tiling->smallTailDataNum = static_cast<uint64_t>(smallTailDataNum);
    tiling->bigTailDataNum = static_cast<uint64_t>(bigTailDataNum);
    tiling->finalsmallTileNum = static_cast<uint64_t>(finalsmallTileNum);
    tiling->finalbigTileNum = static_cast<uint64_t>(finalbigTileNum);
    tiling->tailBlockNum = static_cast<uint64_t>(tailBlockNum);

    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS, OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);
    context->SetBlockDim(coreNum);
    uint64_t tilingKey = 0;
    tilingKey = GET_TPL_TILING_KEY(0);
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;


}



static ge::graphStatus TilingParseForRsqrtGrad([[maybe_unused]] gert::TilingParseContext* context)
{   
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// tiling注册入口.
IMPL_OP_OPTILING(RsqrtGrad).Tiling(RsqrtGradTilingFunc).TilingParse<RsqrtGradCompileInfo>(TilingParseForRsqrtGrad);
} // namespace optiling
