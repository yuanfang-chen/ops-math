/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2025 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Shi Xiangyang <@shi-xiangyang225>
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
 * \file split_tiling.cpp
 * \brief
 */

#include "log/log.h"
#include "util/math_util.h"
#include "tiling_base/tiling_util.h"
#include "tiling_base/tiling_templates_registry.h"
#include "../op_kernel/split_tiling_data.h"
#include "../op_kernel/split_tiling_key.h"

namespace optiling {
    const uint32_t BLOCK_SIZE = 32;
    const uint32_t BUFFER_NUM = 2;
    const uint32_t WS_SYS_SIZE =  16U * 1024U* 1024U; // 16MB
    const uint64_t  UB_DATA_NUMBER_DEFAULT = 6;   
    struct SplitCompileInfo {};
    struct SplitCompileInfoShapeInfo{  
            uint64_t  inputNum{0};
            uint64_t  inputBytes{0};
            uint64_t  tileBlockNum{0};
            uint64_t  tileDataNum{0};
            uint64_t  inputLengthAlign32{0};
            uint64_t  smallCoreDataNum{0};
            uint64_t  bigCoreDataNum{0};
            uint64_t  smallTailDataNum{0};
            uint64_t  bigTailDataNum{0};
            uint64_t  finalSmallTileNum{0};
            uint64_t  finalBigTileNum{0};
            uint64_t  tailBlockNum{0};

            int64_t axis{0};
            uint64_t  shape[8]{0};
            uint64_t  indices_or_sections[10]{0};
            uint64_t  indices_len{0};
            uint64_t  splitLen[11]{0};
            uint64_t  unit{0};
            bool isEven{1};
            uint64_t  srcdim{0};
    };
    //平台信息
    static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
    {
        OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);
        // 获取ubsize coreNum
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
        coreNum = ascendcPlatform.GetCoreNum();
        OP_CHECK_IF(coreNum <= 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
        OP_CHECK_IF(ubSize <= 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
        return ge::GRAPH_SUCCESS;
    }
    //工作空间
    static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
    {
        OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);
        // 系统workspace大小
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
        uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
        // 用户workspace大小（64B 对齐，每个范数一个slot）
        size_t usrSize = WS_SYS_SIZE; // 用户部分
        size_t* currentWorkspace = context->GetWorkspaceSizes(
            1); // 通过框架获取workspace的指针，GetWorkspaceSizes入参为所需workspace的块数。当前限制使用一块。
        currentWorkspace[0] = usrSize + sysWorkspaceSize;
        return ge::GRAPH_SUCCESS;
    }
    //形状属性
    static ge::graphStatus GetShapeAttrsInfo(gert::TilingContext* context, uint64_t ubSize, SplitCompileInfoShapeInfo& info)
    {
        OP_CHECK_IF(
            context == nullptr || context->GetInputShape(0) == nullptr, OP_LOGE(context, "context is nullptr"),
            return ge::GRAPH_FAILED);
        info.inputNum = context->GetInputShape(0)->GetStorageShape().GetShapeSize();
        uint32_t typeLength = 0;
        ge::TypeUtils::GetDataTypeLength(context->GetInputDesc(0)->GetDataType(), typeLength);
        uint64_t inputLength = info.inputNum * typeLength;
        if (info.inputNum == 0) {
            return ge::GRAPH_FAILED;
        }
        info.inputBytes = inputLength / info.inputNum;
        auto dataType = context->GetInputDesc(0)->GetDataType();
        uint64_t ubDataNumber = UB_DATA_NUMBER_DEFAULT;
        switch (dataType) {
            case ge::DT_FLOAT16:
            case ge::DT_INT32:
                ubDataNumber = UB_DATA_NUMBER_DEFAULT;
                break;
            default:
                break;
        }
       
        info.tileBlockNum = (ubSize / BUFFER_NUM / BLOCK_SIZE) / ubDataNumber;
        if (info.inputBytes == 0) {
            return ge::GRAPH_FAILED;
        }
        info.tileDataNum = (info.tileBlockNum * BLOCK_SIZE) / info.inputBytes;
        info.inputLengthAlign32 = (((inputLength + BLOCK_SIZE - 1) / BLOCK_SIZE) * BLOCK_SIZE);
        
        const gert::Shape x1ShapeObj = context->GetInputShape(0)->GetStorageShape();
        size_t  dimNum1 = x1ShapeObj.GetDimNum(); 
        for (uint32_t i = 0; i < dimNum1; ++i) {
            info.shape[i] = static_cast<uint32_t>(x1ShapeObj.GetDim(i));
        }

        const gert::TypedContinuousVector<int64_t>* indices_list = nullptr;
        auto attrs = context->GetAttrs();
        if(attrs) {
            if (attrs->GetListInt(0)) {
                indices_list = context->GetAttrs()->GetListInt(0);
            }
            if (attrs->GetInt(1)){
                info.axis = *(attrs->GetInt(1));
            }
        }
        if (indices_list == nullptr) {
            OP_LOGE(context, "indices_list is nullptr");
            return ge::GRAPH_FAILED;
        }
        const int64_t* indices_or_sections0 = indices_list->GetData();
        int64_t indices_size = static_cast<int64_t>(indices_list->GetSize());
        info.indices_len = indices_size;
        // 将indices_or_sections数组复制到tiling结构中
        uint32_t actual_size = std::min(indices_size, static_cast<int64_t>(10)); // 限制最大复制10个元素（避免数组越界）
        for (uint32_t i = 0; i < actual_size; ++i) {
            info.indices_or_sections[i] = indices_or_sections0[i];
        }
        bool isEven = true;
        if (actual_size > 1) {
            isEven = false; // 多个索引，不是均分
        }
        info.isEven = isEven;

        //ProductExceptAxis
        uint64_t unit = 1;
        uint64_t srcdim = static_cast<uint64_t>(dimNum1);
        if (srcdim > 0) {
            if (info.axis >= static_cast<int64_t>(srcdim)) {
                unit = 1;// invalid axis: 根据策略选择设置 unit=1 或报错
            } else {
                for (uint32_t i = 0; i < srcdim; ++i) {
                    if (i == info.axis) continue;
                    unit *= info.shape[i];
                }
            }
        }
        info.unit = unit;
        info.srcdim = srcdim;

        uint64_t splitLen[11] = {0};//均分后长度存入第0位，否则依次存入
        //preLen
        if(isEven){
                splitLen[0] = info.inputNum /  info.indices_or_sections[0];
        }else{
            if(info.axis >= 0){
                splitLen[0] =  info.indices_or_sections[0] * unit;
                for (uint32_t i = 1; i < actual_size; ++i) {
                    splitLen[i] = ( info.indices_or_sections[i] -  info.indices_or_sections[i - 1]) * unit;
                }
                splitLen[actual_size] = (info.shape[info.axis] -  info.indices_or_sections[actual_size-1])* unit;
            }else{
                splitLen[0] =  info.indices_or_sections[0] ;
                for (uint32_t i = 1; i < actual_size; ++i) {
                    splitLen[i] = ( info.indices_or_sections[i] -  info.indices_or_sections[i - 1]) ;
                }
                splitLen[actual_size] = info.inputNum -  info.indices_or_sections[actual_size-1];
            }
        }
        for(uint32_t i = 0 ; i < 11; i++){
            info.splitLen[i] = splitLen[i];
        }
        return ge::GRAPH_SUCCESS;
    }
    //分块信息
    static ge::graphStatus CalculateCoreBlockNums(int64_t coreNum, SplitCompileInfoShapeInfo& info)
    {
        if(0 == BLOCK_SIZE || 0 == coreNum || 0 == info.tileBlockNum || 0 == info.inputBytes) {
            return ge::GRAPH_FAILED;
        }
        uint64_t everyCoreInputBlockNum = info.inputLengthAlign32 / BLOCK_SIZE / coreNum;
        info.tailBlockNum = (info.inputLengthAlign32 / BLOCK_SIZE) % coreNum;
        info.smallCoreDataNum = everyCoreInputBlockNum * BLOCK_SIZE / info.inputBytes;
        uint64_t smallTileNum = everyCoreInputBlockNum / info.tileBlockNum;
        info.finalSmallTileNum = (everyCoreInputBlockNum % info.tileBlockNum) == 0 ? smallTileNum : smallTileNum + 1;
        info.smallTailDataNum = info.smallCoreDataNum - (info.tileDataNum * smallTileNum);
        info.smallTailDataNum = info.smallTailDataNum == 0 ? info.tileDataNum : info.smallTailDataNum;

        everyCoreInputBlockNum += 1;
        info.bigCoreDataNum = everyCoreInputBlockNum * BLOCK_SIZE / info.inputBytes;
        uint64_t bigTileNum = everyCoreInputBlockNum / info.tileBlockNum;
        info.finalBigTileNum = (everyCoreInputBlockNum % info.tileBlockNum) == 0 ? bigTileNum : bigTileNum + 1;
        info.bigTailDataNum = info.bigCoreDataNum - info.tileDataNum * bigTileNum;
        info.bigTailDataNum = info.bigTailDataNum == 0 ? info.tileDataNum : info.bigTailDataNum;

        return ge::GRAPH_SUCCESS;
    }
    // tiling 分发入口
    static ge::graphStatus SplitTilingFunc(gert::TilingContext* context)
    {
        SplitTilingData* tiling = context->GetTilingData<SplitTilingData>();
        OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
        OP_CHECK_IF(
            memset_s(tiling, sizeof(SplitTilingData), 0, sizeof(SplitTilingData)) != EOK,
            OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);
        //获取平台运行信息
        uint64_t ubSize;
        int64_t coreNum;
        ge::graphStatus ret = GetPlatformInfo(context, ubSize, coreNum);
        OP_CHECK_IF(ret != ge::GRAPH_SUCCESS, OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);
        //获取输入数据信息
        SplitCompileInfoShapeInfo shapeInfo;
        ret = GetShapeAttrsInfo(context, ubSize, shapeInfo);
        OP_CHECK_IF(ret != ge::GRAPH_SUCCESS, OP_LOGE(context, "GetShapeAttrsInfo error"), return ge::GRAPH_FAILED);
        //计算coreNum
        if (shapeInfo.tileDataNum >= shapeInfo.inputNum) {
            coreNum = 1;
        }
        else {
            // There is at least 32B of data on each core, satisfying several settings for several cores. The maximum number of audits is the actual number of audits
            coreNum = (static_cast<uint64_t>(coreNum )< shapeInfo.inputLengthAlign32 / BLOCK_SIZE) ? coreNum : shapeInfo.inputLengthAlign32 / BLOCK_SIZE;
        }
        //计算每个core处理的数据块数
        ret = CalculateCoreBlockNums(coreNum, shapeInfo);
        if (ret != ge::GRAPH_SUCCESS) {
            return ret;
        }
        //设置tiling数据
        tiling->smallCoreDataNum = (uint32_t)shapeInfo.smallCoreDataNum;
        tiling->bigCoreDataNum = (uint32_t)shapeInfo.bigCoreDataNum;
        tiling->tileDataNum = (uint32_t)shapeInfo.tileDataNum;
        tiling->smallTailDataNum = (uint32_t)shapeInfo.smallTailDataNum;
        tiling->bigTailDataNum = (uint32_t)shapeInfo.bigTailDataNum;
        tiling->finalSmallTileNum = (uint32_t)shapeInfo.finalSmallTileNum;
        tiling->finalBigTileNum = (uint32_t)shapeInfo.finalBigTileNum;
        tiling->tailBlockNum = (uint32_t)shapeInfo.tailBlockNum;
        tiling->axis = (int64_t)shapeInfo.axis;
        for(uint32_t i = 0 ; i < 8; i++){
            tiling->shape[i] = (uint32_t)shapeInfo.shape[i];
        }
        tiling->indices_len = (uint32_t)shapeInfo.indices_len;
        for(uint32_t i = 0 ; i < 10; i++){
            tiling->indices_or_sections[i] = (uint32_t)shapeInfo.indices_or_sections[i];
        }
        tiling->isEven = (bool)shapeInfo.isEven;
        tiling->unit = (uint32_t)shapeInfo.unit;
        for(uint32_t i = 0 ; i < 11; i++){
            tiling->splitLen[i] = shapeInfo.splitLen[i];
        }
        tiling->totalNums = (uint32_t)shapeInfo.inputNum;
        tiling->srcdim = (uint32_t)shapeInfo.srcdim;

        std::cout << "=== Split Tiling Info ===" << std::endl;
        std::cout << "coreNum: " << coreNum << std::endl;
        std::cout << "tileDataNum: " << tiling->tileDataNum <<
        ", smallCoreDataNum: " << tiling->smallCoreDataNum <<
        ", bigCoreDataNum: " << tiling->bigCoreDataNum <<
        ", smallTailDataNum: " << tiling->smallTailDataNum <<
        ", bigTailDataNum: " << tiling->bigTailDataNum <<
        ", finalSmallTileNum: " << tiling->finalSmallTileNum <<
        ", finalBigTileNum: " << tiling->finalBigTileNum <<
        ", tailBlockNum: " << tiling->tailBlockNum << std::endl;
        std::cout << "axis: " << tiling->axis << ", isEven: " << tiling->isEven << ", unit: " << tiling->unit << std::endl;
        std::cout << "indices_or_sections: ";
        for(uint32_t i = 0 ; i < 10; i++){
            std::cout << tiling->indices_or_sections[i] << " ";
        }
        std::cout <<"indices_len :"<< tiling->indices_len <<  std::endl;
        std::cout << "splitLen: ";
        for(uint32_t i = 0 ; i < 11; i++){
            std::cout << tiling->splitLen[i] << " ";
        }
        std::cout <<"totalNums :"<< tiling->totalNums <<  std::endl;
        std::cout <<"srcdim :"<< tiling->srcdim <<  std::endl;
        std::cout << std::endl;

        //计算workspace大小
        OP_CHECK_IF(GetWorkspaceSize(context) != ge::GRAPH_SUCCESS, OP_LOGE(context, "GetWorkspaceSize error"), return ge::GRAPH_FAILED);
        context->SetBlockDim(coreNum);
        // 设置tilingKey.
        uint32_t tilingKey = 0;
        if (context->GetInputDesc(0)->GetDataType() == ge::DT_FLOAT) {
            tilingKey = GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_0);
        }else if(context->GetInputDesc(0)->GetDataType() == ge::DT_INT32){
            tilingKey = GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_1);
        }
        context->SetTilingKey(tilingKey);
        return ge::GRAPH_SUCCESS;
    }

    static ge::graphStatus TilingParseForSplit([[maybe_unused]] gert::TilingParseContext* context)
    {   
        return ge::GRAPH_SUCCESS;
    }

    // tiling注册入口.
    IMPL_OP_OPTILING(Split).Tiling(SplitTilingFunc).TilingParse<SplitCompileInfo>(TilingParseForSplit);
} // namespace optiling