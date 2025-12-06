/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2025 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Li Zhi <@hitLeechi>
 * - Su Tonghua <@sutonghua>
 *
 * This program is free software: you can redistribute it and/or modify it.
 * Licensed under the CANN Open Software License Agreement Version 2.0 (the "License").
 * You may not use this file except in compliance with the License.
 * See the LICENSE file at the root of the repository for the full text of the License.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTIES OF ANY KIND, EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*!
 * \file range_infer.cpp
 * \brief
 */

#include "log/log.h"
#include "util/math_util.h"
#include "tiling_base/tiling_util.h"
#include "tiling_base/tiling_templates_registry.h"
#include "../op_kernel/range_tiling_data.h"
#include "../op_kernel/range_tiling_key.h"

namespace optiling {

using namespace Ops::Math::OpTiling;
struct RangeCompileInfo {};
const uint32_t BLOCK_SIZE = 32;
const uint32_t BUFFER_NUM = 2;                                                       
const uint32_t UB_BLOCK_NUM = 100;
const uint32_t MAX_AVAILABLE_UB_BLOCK_NUM = UB_BLOCK_NUM / BUFFER_NUM * BUFFER_NUM;

void TilingParamsCalc(uint32_t length, uint32_t alignNum,
                      uint32_t &tileNum, uint32_t &tileLength, uint32_t &lastTileLength)
{
    uint32_t maxPerCoreElem = alignNum * MAX_AVAILABLE_UB_BLOCK_NUM;  
    tileNum = length / maxPerCoreElem;  
    if ((length % maxPerCoreElem == 0U) || (tileNum == 0U)) 
    {
        if (tileNum == 0U) tileNum = (length + alignNum - 1) / alignNum;                                                                           
        if (length < maxPerCoreElem) 
        {
            uint32_t blockCount = (length + alignNum - 1) / alignNum;  
            blockCount = (blockCount + BUFFER_NUM - 1) / BUFFER_NUM * BUFFER_NUM;                             
            tileLength = blockCount * alignNum; 
            lastTileLength = (tileNum == 1) ? length : (length % alignNum == 0 ? alignNum : length % alignNum);
        } 
        else 
        {
            tileLength = maxPerCoreElem;
            lastTileLength = length - (tileNum - 1) * tileLength;
        }
    } 
    else 
    {
        tileNum++;
        tileLength = maxPerCoreElem;
        lastTileLength = length - (tileNum - 1) * tileLength;
    }
}

static ge::graphStatus RangeTilingFunc(gert::TilingContext* context)
{
    printf("[TilingFunc] ENTER\n");
    
    // 检查context指针是否为空
    if (context == nullptr) {
        printf("[TilingFunc] ERROR: TilingContext is null!\n");
        return ge::GRAPH_FAILED;
    }

    //查询平台信息
    uint64_t ubSize;
    uint32_t dataTypeSize = 4; //输出float
    uint32_t alignNum = BLOCK_SIZE / dataTypeSize;
    auto platformInfo = context->GetPlatformInfo();
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    auto coreNum = ascendcPlatform.GetCoreNum();

    RangeTilingData* tiling = context->GetTilingData<RangeTilingData>();
        OP_CHECK_IF(
        memset_s(tiling, sizeof(RangeTilingData), 0, sizeof(RangeTilingData)) != EOK,
        OP_LOGE(context, "set tiling data error"), 
        return ge::GRAPH_FAILED);    

    //获取输入信息
    auto tensorStart = context->GetInputTensor(0);
    auto tensorEnd = context->GetInputTensor(1);
    auto tensorStep = context->GetInputTensor(2);
    
    if (tensorStart == nullptr || tensorEnd == nullptr || tensorStep == nullptr) {
        printf("[TilingFunc] ERROR: One or more input tensors are null!\n");
        return ge::GRAPH_FAILED;
    }
    
    // 计算Range的输出长度: ceil((end - start) / step)
    float startVal = 0.0f, endVal = 0.0f, stepVal = 1.0f;
    
    // 根据数据类型获取值
    const auto inputDataType_1 = context->GetInputDesc(0)->GetDataType();
    const auto inputDataType_2 = context->GetInputDesc(1)->GetDataType();
    const auto inputDataType_3 = context->GetInputDesc(2)->GetDataType();
    printf("[TilintFunc] initsuccess\n");


    // 获取start值
    switch(inputDataType_1) {
        case ge::DT_FLOAT:
            startVal = *tensorStart->GetData<float>();
            break;
        case ge::DT_INT64:
            startVal = static_cast<float>(*tensorStart->GetData<int64_t>());
            break;
        default:
            printf("[TilingFunc] ERROR: Unsupported start data type\n");
            return ge::GRAPH_FAILED;
    }
    
    // 获取end值
    switch(inputDataType_2) {
        case ge::DT_FLOAT:
            endVal = *tensorEnd->GetData<float>();
            break;
        case ge::DT_INT64:
            endVal = static_cast<float>(*tensorEnd->GetData<int64_t>());
            break;
        default:
            printf("[TilingFunc] ERROR: Unsupported end data type\n");
            return ge::GRAPH_FAILED;
    }
    
    // 获取step值
    switch(inputDataType_3) {
        case ge::DT_FLOAT:
            stepVal = *tensorStep->GetData<float>();
            break;
        case ge::DT_INT64:
            stepVal = static_cast<float>(*tensorStep->GetData<int64_t>());
            break;
        default:
            printf("[TilingFunc] ERROR: Unsupported step data type\n");
            return ge::GRAPH_FAILED;
    }
    printf("[TilingFunc] ENTER COMPUTE:startVal=%.6f, endVal=%.6f, stepVal=%.6f\n", startVal, endVal, stepVal);
    // 计算输出长度: ceil(abs(end - start) / abs(step))
    float diff = std::abs(endVal - startVal);
    float stepAbs = std::abs(stepVal);
    int64_t totalLength = static_cast<int64_t>(std::ceil(diff / stepAbs));
    uint32_t totalLengthAligned = (totalLength % alignNum == 0U)
        ? totalLength
        : ((totalLength + alignNum - 1) / alignNum) * alignNum;

    if ((totalLengthAligned / alignNum) % coreNum == 0U) 
    {   
        uint32_t blockLength = totalLengthAligned / coreNum;
        uint32_t tileNum, tileLength, lastTileLength;

        TilingParamsCalc(blockLength, alignNum, tileNum, tileLength, lastTileLength);

        tiling->blockLength=blockLength;
        tiling->tileNum=tileNum;
        tiling->tileLength=tileLength;
        tiling->lastTileLength=lastTileLength;
        tiling->isEvenCore=1U;
    } 
    else 
    {   
        uint32_t totalBlockCount = totalLengthAligned / alignNum;  
        uint32_t formerNum = totalBlockCount % coreNum;           
        uint32_t tailNum = coreNum - formerNum;               

        uint32_t formerBlockCount = (totalBlockCount + coreNum - 1) / coreNum;
        uint32_t tailBlockCount = totalBlockCount / coreNum;
        uint32_t formerLength = formerBlockCount * alignNum;
        uint32_t tailLength = tailBlockCount * alignNum;

        uint32_t fTileNum, fTileLen, fLastTileLen;
        TilingParamsCalc(formerLength, alignNum, fTileNum, fTileLen, fLastTileLen);
        
        uint32_t tTileNum, tTileLen, tLastTileLen;
        TilingParamsCalc(tailLength, alignNum, tTileNum, tTileLen, tLastTileLen);

        tiling->formerNum=formerNum;
        tiling->formerLength=formerLength;
        tiling->formerTileNum=fTileNum;
        tiling->formerTileLength=fTileLen;
        tiling->formerLastTileLength=fLastTileLen;

        tiling->tailNum=tailNum;
        tiling->tailLength=tailLength;
        tiling->tailTileNum=tTileNum;
        tiling->tailTileLength=tTileLen;
        tiling->tailLastTileLength=tLastTileLen;
        tiling->isEvenCore=0U;    
    }
   
    // 设置数据类型
    tiling->dataTypeStart=inputDataType_1;
    tiling->dataTypeEnd=inputDataType_2;
    tiling->dataTypeStep=inputDataType_3;

    tiling->totalLength=totalLength;
    tiling->totalLengthAligned=totalLengthAligned;          
    context->SetBlockDim(coreNum);
    printf("[TilingFunc] tilingparams success\n");
    printf("hellorange\n");

    printf("[TilingFunc] SetDataSize success\n");
    auto ws_num = context->GetWorkspaceNum();
    printf("[TilingFunc] workspace num=%zu\n", ws_num);
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    if (currentWorkspace == nullptr) {
        printf("[TilingFunc] ERROR: GetWorkspaceSizes returned null\n");
        return ge::GRAPH_FAILED;
    }
    currentWorkspace[0] = 0;
    printf("[TilingFunc] EXIT\n");


   ge::DataType start_type,end_type,step_type;
    // 获取数据类型
    auto inputStartDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputStartDesc);
    start_type = inputStartDesc->GetDataType();

    auto inputEndDesc = context->GetInputDesc(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputEndDesc);
    end_type = inputEndDesc->GetDataType();
    uint64_t tilingKey = 0;

    auto inputStepDesc = context->GetInputDesc(2);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputStepDesc);
    step_type = inputStepDesc->GetDataType();
    


        
    tilingKey = GET_TPL_TILING_KEY(start_type, end_type,step_type);
        OP_CHECK_IF(
            context->SetTilingKey(tilingKey) != ge::GRAPH_SUCCESS, 
            OP_LOGE(context, "SetTilingKey failed"), 
            return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}


static ge::graphStatus TilingParseForRange([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

// tiling注册入口
IMPL_OP_OPTILING(Range)
    .Tiling(RangeTilingFunc)
    .TilingInputsDataDependency({0,1,2})
    .TilingParse<RangeCompileInfo>(TilingParseForRange);
} // namespace optiling
