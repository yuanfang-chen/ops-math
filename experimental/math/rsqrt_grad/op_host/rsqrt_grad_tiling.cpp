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
     #define UB_DATA_NUM_INT32_FLOAT 6U
     
     struct RsqrtGradCompileInfo {};
     
 // workspace定义必须在前
 static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
 {
     size_t usrSize = 0;
     auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
     uint64_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
     size_t* currentWorkspace = context->GetWorkspaceSizes(1); 
     currentWorkspace[0] = usrSize + sysWorkspaceSize;
     return ge::GRAPH_SUCCESS;
 }
 
 // 提取：获取平台信息
 static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum, uint64_t BLOCK_SIZE)
 {
     OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);
     auto PlatformInfo = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
     PlatformInfo.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
     coreNum = PlatformInfo.GetCoreNum();
     
     OP_CHECK_IF(ubSize <= 0, OP_LOGE(context, "ubSize error"), return ge::GRAPH_FAILED);
     OP_CHECK_IF(coreNum <= 0, OP_LOGE(context, "coreNum error"), return ge::GRAPH_FAILED);
     OP_CHECK_IF(BLOCK_SIZE <= 0, OP_LOGE(context, "BLOCK_SIZE error"), return ge::GRAPH_FAILED);
 
     return ge::GRAPH_SUCCESS;
 } 
 
 static ge::graphStatus GetDataTypeAndUbNum(gert::TilingContext* context, uint32_t& typeLength, int32_t& ubDataNumber) 
 {
     ge::DataType dataType = context->GetInputDesc(0)->GetDataType();
     ge::TypeUtils::GetDataTypeLength(dataType, typeLength);
     ubDataNumber = 0;
 
     if (dataType == ge::DT_FLOAT16 || dataType == ge::DT_BF16) {
         ubDataNumber = UB_DATA_NUM_HALF;
     } else if (dataType == ge::DT_INT8) {
         ubDataNumber = UB_DATA_NUM_INT8;
     } else if (dataType == ge::DT_INT32 || dataType == ge::DT_FLOAT) {
         ubDataNumber = UB_DATA_NUM_INT32_FLOAT; // 修复：使用上面正确的宏名称
     }
 
     OP_CHECK_IF(ubDataNumber == 0, OP_LOGE(context, "ubDataNumber is 0"), return ge::GRAPH_FAILED);
     OP_CHECK_IF(typeLength == 0, OP_LOGE(context, "typeLength is 0"), return ge::GRAPH_FAILED);
     return ge::GRAPH_SUCCESS;
 }
 
 static ge::graphStatus ComputeAndSetCoreParams(
     uint64_t totalBlockNum, int64_t coreNum, uint64_t tileBlockNum, uint64_t tileDataNum,
     uint32_t typeLength, uint64_t BLOCK_SIZE, RsqrtGradTilingData* tiling)
 {
     if (BLOCK_SIZE == 0 || coreNum == 0 || tileBlockNum == 0 || typeLength == 0 || tileDataNum == 0) {
         return ge::GRAPH_FAILED;
     }
     
     uint64_t everyCoreInputBlockNum = totalBlockNum / coreNum;
     uint64_t tailBlockNum = totalBlockNum % coreNum;
     // Small Core 计算
     uint64_t smallTileNum = everyCoreInputBlockNum / tileBlockNum;
     uint64_t smallCoreDataNum = (everyCoreInputBlockNum * BLOCK_SIZE) / typeLength;
     uint64_t finalsmallTileNum = (smallCoreDataNum % tileDataNum == 0) ? smallTileNum : smallTileNum + 1;
     uint64_t smallTailDataNum = smallCoreDataNum - smallTileNum * tileDataNum;
     smallTailDataNum = (smallTailDataNum == 0) ? tileDataNum : smallTailDataNum;
 
     // Big Core 计算
     uint64_t bigCoreInputBlockNum = (totalBlockNum % coreNum == 0) ? everyCoreInputBlockNum : everyCoreInputBlockNum + 1;
     uint64_t bigTileNum = bigCoreInputBlockNum / tileBlockNum;
     uint64_t bigCoreDataNum = (bigCoreInputBlockNum * BLOCK_SIZE) / typeLength;
     uint64_t finalbigTileNum = (bigCoreDataNum % tileDataNum == 0) ? bigTileNum : bigTileNum + 1;
     uint64_t bigTailDataNum = bigCoreDataNum - bigTileNum * tileDataNum;
     bigTailDataNum = (bigTailDataNum == 0) ? tileDataNum : bigTailDataNum;
 
     // 直接对 tiling 赋值
     tiling->smallCoreDataNum = smallCoreDataNum;
     tiling->bigCoreDataNum = bigCoreDataNum;
     tiling->tileDataNum = tileDataNum;
     tiling->smallTailDataNum = smallTailDataNum;
     tiling->bigTailDataNum = bigTailDataNum;
     tiling->finalsmallTileNum = finalsmallTileNum;
     tiling->finalbigTileNum = finalbigTileNum;
     tiling->tailBlockNum = tailBlockNum;
 
     return ge::GRAPH_SUCCESS;
 }
 
 // tiling 分发入口（现在变得非常清爽，彻底解决超长问题）
 static ge::graphStatus RsqrtGradTilingFunc(gert::TilingContext* context)
 {
     RsqrtGradTilingData* tiling = context->GetTilingData<RsqrtGradTilingData>();
     OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
     OP_CHECK_IF(memset_s(tiling, sizeof(RsqrtGradTilingData), 0, sizeof(RsqrtGradTilingData)) != EOK,
                 OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);
 
     uint64_t BLOCK_SIZE = Ops::Base::GetUbBlockSize(context);
     uint64_t ubSize = 0;
     int64_t coreNum = 0;
     if (GetPlatformInfo(context, ubSize, coreNum, BLOCK_SIZE) != ge::GRAPH_SUCCESS) {
         return ge::GRAPH_FAILED;
     }
     // 获取数据类型信息
     uint32_t typeLength = 0;
     int32_t ubDataNumber = 0;
     if (GetDataTypeAndUbNum(context, typeLength, ubDataNumber) != ge::GRAPH_SUCCESS) {
         return ge::GRAPH_FAILED;
     }
     //基础 Tiling 计算
     auto inputShapePtr = context->GetInputShape(0);
     uint64_t inputNum = inputShapePtr->GetStorageShape().GetShapeSize();
     
     if (BLOCK_SIZE == 0 || typeLength == 0 || ubDataNumber == 0 ) {
        return ge::GRAPH_FAILED;
    }
     uint64_t tileBlockNum = (ubSize / BLOCK_SIZE) / ubDataNumber;
     uint64_t tileDataNum = (tileBlockNum * BLOCK_SIZE) / typeLength;
     uint64_t totalLength = inputNum * typeLength;
     uint64_t inputLengthAlgin32 = ((totalLength + BLOCK_SIZE - 1) / BLOCK_SIZE) * BLOCK_SIZE;
     uint64_t totalBlockNum = inputLengthAlgin32 / BLOCK_SIZE;
 
     coreNum = (inputNum <= tileDataNum) ? 1 : 
               ((static_cast<uint64_t>(coreNum) < totalBlockNum) ? coreNum : totalBlockNum);
 
     // 计算并分配多核参数
     if (ComputeAndSetCoreParams(totalBlockNum, coreNum, tileBlockNum, tileDataNum, typeLength, BLOCK_SIZE, tiling) != ge::GRAPH_SUCCESS) {
         OP_LOGE(context, "ComputeAndSetCoreParams error");
         return ge::GRAPH_FAILED;
     }
     // 设置 Workspace 与上下文
     if (GetWorkspaceSize(context) != ge::GRAPH_SUCCESS) {
         OP_LOGE(context, "GetWorkspaceSize error");
         return ge::GRAPH_FAILED;
     }
     context->SetBlockDim(coreNum);
     context->SetTilingKey(GET_TPL_TILING_KEY(0));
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