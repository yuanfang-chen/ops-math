/**
 * This program is free software, you can redistribute it and/or modify it.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file round_tiling.cpp
 * \brief
*/

#include "log/log.h"
#include "util/math_util.h"
#include "tiling_base/tiling_util.h"
#include "tiling/platform/platform_ascendc.h"
#include "register/op_impl_registry.h"
#include "tiling_base/tiling_templates_registry.h"
#include <cmath>
#include "../op_kernel/round_tiling_data.h"
#include "../op_kernel/round_tiling_key.h"


namespace optiling {
    using namespace Ops::Math::OpTiling;
    const uint32_t BLOCK_SIZE = 32; // 固定值，数据搬运和数据计算的最小单位为block，每个block32个字节
    const uint32_t BUFFER_NUM = 2; // 做double buffer，计算优化tips
    struct RoundCompileInfo {};


static ge::graphStatus TilingParseRound([[maybe_unused]] gert::TilingParseContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);
    size_t usrSize = 0;
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t* currentWorkspace = context->GetWorkspaceSizes(
        1); // 通过框架获取workspace的指针，GetWorkspaceSizes入参为所需workspace的块数。当前限制使用一块。
    currentWorkspace[0] = usrSize + sysWorkspaceSize;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    RoundTilingData* tiling = context->GetTilingData<RoundTilingData>();

    uint64_t ubSize = 0; // Ub大小
    uint32_t bigCoreDataNum = 0;
    uint32_t bigTileNum = 0;
    uint32_t finalBigTileNum = 0;
    uint32_t bigTailDataNum = 0;
    int64_t decimals = 0;  
    uint32_t ubDataNumber=8;

    // 获取属性值
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const int64_t* decimals_ptr = attrs->GetInt(0);
        if (decimals_ptr != nullptr) decimals = *decimals_ptr;
    }


    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo()); // 获取计算平台
    // 根据计算平台计算Ub大小，计算核一次能够处理的数据收到Ub大小的限制，因此需要根据Ub大小将每个核需要处理的数据进行批次拆分
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize); 
    auto coreNum = ascendcPlatform.GetCoreNum(); //获取有几个AIcore可用，未来分配AICore核数不要超过物理核数

    // 处理器判断，若该处理费不是910B且不是310B，则不支持BF16类型
    auto socVersion = ascendcPlatform.GetSocVersion();
    if (socVersion != platform_ascendc::SocVersion::ASCEND910B && socVersion != platform_ascendc::SocVersion::ASCEND310B && context->GetInputDesc(0)->GetDataType() == ge::DT_BF16)
    {
        return ge::GRAPH_FAILED;
    }

    // 从context中获取第零个输入（也就是x），获取它的形状，获取形状总尺寸，也就是x的所有分量相乘（也就是总共需要计算这么多数值）
    uint32_t inputNum = context->GetInputShape(0)->GetStorageShape().GetShapeSize();

    // 获取第零个输入的描述信息（GetInputDesc），获取它的数据类型（GetDataType），计算该数据类型占的内存空间，有多少字节，赋值给typeLength
    uint32_t typeLength = 0;
    ge::TypeUtils::GetDataTypeLength(context->GetInputDesc(0)->GetDataType(), typeLength);
    if (inputNum == 0)
    {
        return ge::GRAPH_FAILED;
    }
    uint32_t inputLength = inputNum * typeLength; // 输入数据占内存总大小
    uint32_t inputBytes = inputLength / inputNum;

    // 没有核心可用，退出
    if (coreNum == 0 || BLOCK_SIZE == 0)
    {
        return ge::GRAPH_FAILED;
    }

    /*
        根据数据类型，分配不同大小的ubDataNumber，因为Ascend api可能不支持某些数据类型，计算的时候需要进行转换，
        因此可能存在动态的临时变量
        float16:2个字节
        float32:4个字节
        int32：4个字节
        int8：1个字节

    */
    // int32：x，y，decimals(用于缩放);float16和bf16，需要临时变量x，y，decimals，tmp（格式转换）。
    ge::DataType dataType = context->GetInputDesc(0)->GetDataType();

    if (dataType == ge::DT_INT32) {
        // x, y → 2 个
        ubDataNumber =  4;
    } else if (dataType == ge::DT_FLOAT16 || dataType == ge::DT_BF16) {
        if (decimals) {
            // x(x2), y(x2), round_temp (x2), x_as_float32 (x2), x_scaled (x2) → 共 10 个
            ubDataNumber =  10;
        } else {
            // x(x2), y(x2), round_temp (x2), x_as_float32 (x2) → 共 8 个
            ubDataNumber =  8;
        }
    } else if (dataType == ge::DT_FLOAT) {
        if (decimals) {
            // x(x2), y(x2), round_temp, x_scaled → 6 个
            ubDataNumber = 6;
        } else {
            // x(x2), y(x2), round_temp → 5 个
            ubDataNumber =  5;
        }
    } else {
        // 不支持的类型，退出
        return ge::GRAPH_FAILED;
    }
    /* 每一小块数据块大小：
        总共能存（ubSize / BLOCK_SIZE）个block，
        每个block做buffer优化，能存ubSize / BLOCK_SIZE /BUFFER_NUM /个块数据
        总共要存储ubDataNumber个变量，每个变量存储ubSize / BLOCK_SIZE /BUFFER_NUM /ubDataNumber个数据块
    */
    uint32_t tileBlockNum = ubSize / BLOCK_SIZE / ubDataNumber;
    
    /*
        计算每个分块有多少个数值：
        总共tileBlockNum个数据块，每个数据块占BLOCK_SIZE（32字节），总共能存储tileBlockNum * BLOCK_SIZE个字节
        每个自然数据占inputBytes个字节，总共单次可计算tileDataNum个数据
    */ 
    uint32_t tileDataNum = (tileBlockNum * BLOCK_SIZE) / inputBytes;

    // 对输入数据做向上32对齐，因为最小的计算单元占32字节（一个block_size）,固定公式
    uint32_t inputLengthAlgin32 = (((inputLength + BLOCK_SIZE - 1) / BLOCK_SIZE) * BLOCK_SIZE);

    // 如果一个核能计算完，就单核计算
    if (inputNum <= tileDataNum)
    {
        coreNum = 1;
    }
    else
    {
        // 计算所需核数，若4个核心，要计算5个block，那就用4个核心算，如果4个核心要计算3个block，那就用3个核心算
        coreNum = (coreNum < inputLengthAlgin32 / BLOCK_SIZE) ? coreNum : inputLengthAlgin32 / BLOCK_SIZE;
        // 万一算出来零，我们用1个核算
        coreNum = (coreNum >= 1) ? coreNum : 1;
    }

    // 每个核心需要计算的block数目
    uint32_t everyCoreInputBlockNum = inputLengthAlgin32 / BLOCK_SIZE / coreNum;
    // 剩下大核需要计算的block数目，比如42个block，4个核计算，那就余两个block，前面的核心没人分一个，即有两个大核
    uint32_t tailBlockNum = (inputLengthAlgin32 / BLOCK_SIZE) % coreNum;

    // 小核要计算的数据
    uint32_t smallCoreDataNum = everyCoreInputBlockNum * BLOCK_SIZE / inputBytes;
    // uint64_t smallTileNum = smallCoreDataNum / tileDataNum;
    uint32_t smallTileNum = everyCoreInputBlockNum / tileBlockNum;
    uint32_t finalSmallTileNum = (everyCoreInputBlockNum % tileBlockNum) == 0 ? smallTileNum : smallTileNum + 1;
    uint32_t smallTailDataNum = smallCoreDataNum - (tileDataNum * smallTileNum);
    smallTailDataNum = smallTailDataNum == 0 ? tileDataNum : smallTailDataNum;

    // 有大核，计算大核分配，若刚好，则不计算大核的分配
    if (0 != tailBlockNum)
    {
        everyCoreInputBlockNum += 1;
        bigCoreDataNum = everyCoreInputBlockNum * BLOCK_SIZE / inputBytes;
        bigTileNum = bigCoreDataNum / tileDataNum;
        finalBigTileNum = (everyCoreInputBlockNum % tileBlockNum) == 0 ? bigTileNum : bigTileNum + 1;
        bigTailDataNum = bigCoreDataNum - (tileDataNum * bigTileNum);
        bigTailDataNum = bigTailDataNum == 0 ? tileDataNum : bigTailDataNum;
    }
    tiling->smallCoreDataNum=((uint32_t)smallCoreDataNum);
    tiling->bigCoreDataNum=((uint32_t)bigCoreDataNum);
    tiling->tileDataNum=((uint32_t)tileDataNum);
    tiling->smallTailDataNum=((uint32_t)smallTailDataNum);
    tiling->bigTailDataNum=((uint32_t)bigTailDataNum);
    tiling->finalSmallTileNum=((uint32_t)finalSmallTileNum);
    tiling->finalBigTileNum=((uint32_t)finalBigTileNum);
    tiling->tailBlockNum=((uint32_t)tailBlockNum);
    float decimals_float = static_cast<float>(std::pow(10, decimals));
    context->SetTilingKey(0);
    tiling->decimals=((float)decimals_float);
    context->SetBlockDim(coreNum);

    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS, OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;

}
IMPL_OP_OPTILING(Round).Tiling(TilingFunc).TilingParse<RoundCompileInfo>(TilingParseRound);  
}

