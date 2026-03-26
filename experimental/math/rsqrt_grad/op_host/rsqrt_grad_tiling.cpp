/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

 #include "log/log.h"
 #include "util/math_util.h"
 #include "op_host/tiling_util.h"
 #include "op_host/tiling_templates_registry.h"
 #include "../op_kernel/rsqrt_grad_tiling_data.h"
 #include "../op_kernel/rsqrt_grad_tiling_key.h"
 #include "util/platform_util.h"
 
 namespace optiling {
 
     //优化 防止二次访存
     #define UB_DATA_NUM_HALF 10U
     #define UB_DATA_NUM_INT8 24U
     #define UB_DATA_NUM_INT32_FLOAT 6U
 
     #define UB_DATA_SINGLE_NUM_HALF 7U //6会溢出
     #define UB_DATA_SINGLE_NUM_INT8 22U
     #define UB_DATA_SINGLE_NUM_FLOAT 3U
     //优化 双缓冲
     constexpr uint32_t BUFFER_NUM = 2;
     constexpr uint32_t WS_SYS_SIZE = 0;
 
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
 
 // 获取平台信息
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
 
 static ge::graphStatus GetDataTypeAndUbNum(
     gert::TilingContext* context, uint64_t inputNum, uint64_t BLOCK_SIZE, uint64_t coreNum, uint64_t ubSize,uint64_t& buffersign, 
     uint32_t& typeLength, uint32_t& ubDataNumber, uint64_t& totalLength, uint64_t& inputLengthAlign32, 
     uint64_t& totalBlockNum) 
 {
     ge::DataType dataType = context->GetInputDesc(0)->GetDataType();
     ge::TypeUtils::GetDataTypeLength(dataType, typeLength);
     OP_CHECK_IF(typeLength == 0, OP_LOGE(context, "typeLength is 0"), return ge::GRAPH_FAILED);
     OP_CHECK_IF(BLOCK_SIZE == 0, OP_LOGE(context, "BLOCK_SIZE is 0"), return ge::GRAPH_FAILED);
    
     totalLength = inputNum * typeLength;
     inputLengthAlign32 = ((totalLength + BLOCK_SIZE - 1) / BLOCK_SIZE) * BLOCK_SIZE;
     totalBlockNum = inputLengthAlign32 / BLOCK_SIZE;
     
     uint64_t ubAlignedSize = (ubSize / BLOCK_SIZE) * BLOCK_SIZE; 
     ubDataNumber = 0;
 
     //优化：默认双缓冲对小数据类型性能较差,因此要判断
     if (dataType == ge::DT_FLOAT16 || dataType == ge::DT_BF16) {
         if (inputLengthAlign32 < coreNum * (ubAlignedSize / UB_DATA_SINGLE_NUM_HALF)) {
             ubDataNumber = UB_DATA_SINGLE_NUM_HALF;
             buffersign =0;
             
         } else {
             ubDataNumber = UB_DATA_NUM_HALF;
         }
     } else if (dataType == ge::DT_INT8) {
         if (inputLengthAlign32 < coreNum * (ubAlignedSize / UB_DATA_SINGLE_NUM_INT8)) {
             ubDataNumber = UB_DATA_SINGLE_NUM_INT8;
             buffersign=0;
         } else {
             ubDataNumber = UB_DATA_NUM_INT8;
         }
     } else if (dataType == ge::DT_INT32 || dataType == ge::DT_FLOAT) {
         if (inputLengthAlign32 < coreNum * (ubAlignedSize / UB_DATA_SINGLE_NUM_FLOAT)) {
             ubDataNumber = UB_DATA_SINGLE_NUM_FLOAT;
             buffersign =0;

         } else {
             ubDataNumber = UB_DATA_NUM_INT32_FLOAT;

         }
     }
 
     OP_CHECK_IF(ubDataNumber == 0, OP_LOGE(context, "ubDataNumber is 0"), return ge::GRAPH_FAILED);
     return ge::GRAPH_SUCCESS;
 }
 
 static ge::graphStatus ComputeAndSetCoreParams(
     uint64_t totalBlockNum, int64_t coreNum, uint64_t tileBlockNum, uint64_t tileDataNum,
     uint32_t typeLength, uint64_t BLOCK_SIZE,uint64_t buffersign, RsqrtGradTilingData* tiling)
 {
     if (BLOCK_SIZE == 0 || coreNum == 0 || tileBlockNum == 0 || typeLength == 0 || tileDataNum == 0) {
         return ge::GRAPH_FAILED;
     }
     
     uint64_t everyCoreInputBlockNum = totalBlockNum / coreNum;
     uint64_t tailBlockNum = totalBlockNum % coreNum;
 
     uint64_t smallTileNum = everyCoreInputBlockNum / tileBlockNum;
     uint64_t smallCoreDataNum = (everyCoreInputBlockNum * BLOCK_SIZE) / typeLength;
     uint64_t finalsmallTileNum = (smallCoreDataNum % tileDataNum == 0) ? smallTileNum : smallTileNum + 1;
     uint64_t smallTailDataNum = smallCoreDataNum - smallTileNum * tileDataNum;
     smallTailDataNum = (smallTailDataNum == 0) ? tileDataNum : smallTailDataNum;
 
     uint64_t bigCoreInputBlockNum = (totalBlockNum % coreNum == 0) ? everyCoreInputBlockNum : everyCoreInputBlockNum + 1;
     uint64_t bigTileNum = bigCoreInputBlockNum / tileBlockNum;
     uint64_t bigCoreDataNum = (bigCoreInputBlockNum * BLOCK_SIZE) / typeLength;
     uint64_t finalbigTileNum = (bigCoreDataNum % tileDataNum == 0) ? bigTileNum : bigTileNum + 1;
     uint64_t bigTailDataNum = bigCoreDataNum - bigTileNum * tileDataNum;
     bigTailDataNum = (bigTailDataNum == 0) ? tileDataNum : bigTailDataNum;
 
     tiling->buffersign =buffersign;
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
 
 // tiling 分发入口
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
 
     auto inputShapePtr = context->GetInputShape(0);
     uint64_t inputNum = inputShapePtr->GetStorageShape().GetShapeSize();
     
     uint32_t typeLength = 0;
     uint32_t ubDataNumber = 0;
     uint64_t totalLength = 0;
     uint64_t inputLengthAlign32 = 0;
     uint64_t totalBlockNum = 0;
     uint64_t buffersign = 1;//优化
 
     // 获取数据类型并计算单双缓冲参数
     if (GetDataTypeAndUbNum(context, inputNum, BLOCK_SIZE, coreNum, ubSize,buffersign, typeLength, ubDataNumber, totalLength, inputLengthAlign32, totalBlockNum) != ge::GRAPH_SUCCESS) {
         return ge::GRAPH_FAILED;
     }
 
     if (BLOCK_SIZE == 0 || typeLength == 0 || ubDataNumber == 0 ) {
         return ge::GRAPH_FAILED;
     }
 
   
     uint64_t tileBlockNum = (ubSize / BLOCK_SIZE) / ubDataNumber;
     uint64_t tileDataNum = (tileBlockNum * BLOCK_SIZE) / typeLength;
 
     // 避免同步开销过大
     coreNum = (inputNum <= tileDataNum) ? 1 : 
                    ((static_cast<uint64_t>(coreNum) < inputLengthAlign32 / BLOCK_SIZE) ? coreNum : inputLengthAlign32 / BLOCK_SIZE);
    

     if (ComputeAndSetCoreParams(totalBlockNum, coreNum, tileBlockNum, tileDataNum, typeLength, BLOCK_SIZE,buffersign, tiling) != ge::GRAPH_SUCCESS) {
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
 
 // tiling注册入口
 IMPL_OP_OPTILING(RsqrtGrad).Tiling(RsqrtGradTilingFunc).TilingParse<RsqrtGradCompileInfo>(TilingParseForRsqrtGrad);
 
 } // namespace optiling