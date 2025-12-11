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
 * \file floor_mod_tiling.cpp
 * \brief
 */

#include "log/log.h"
#include "platform/platform_ascendc.h"
#include "register/op_impl_registry.h"
#include "util/math_util.h"
#include "register/tilingdata_base.h"

#include "../op_kernel/floor_mod_tiling_data.h"
#include "../op_kernel/floor_mod_tiling_key.h"
#include "torch_extension/tiling_utils.h"

using namespace ge;

namespace FloorModNs {

class FloorModTiling {
  public:
    // 【修改点1】：将最小粒度从 64 提升到 2048
    // 64 太小了，会导致小 shape 启动过多核，引入巨大的调度开销
    // 经验值：1024 或 2048 是比较好的平衡点 (TBE 约为 1024)
    constexpr static int64_t MINIMUM_ELEMENT_PER_CORE = 1024; 
    
    constexpr static int64_t DATA_BLOCK = 64;
    constexpr static int64_t RESERVERD_UB_SIZE = 1024;
    
    template<typename T>
    static void FloorModCommonTiling(T x, FloorModTilingData& tilingData, uint32_t coreNum, uint64_t ubSize, uint32_t ubDivider) {
      int64_t elementCount = 1;

      for(uint16_t i = 0; i < TilingUtils::GetDimNum(x); i++) {
        elementCount *= TilingUtils::GetDim(x, i);
      }

      // 【修改点2】：核心计算逻辑
      // 优先保证每个核“吃饱”（满足 MINIMUM_ELEMENT_PER_CORE）
      // 只有数据量足够大时，才增加核数
      uint32_t blockDim = (elementCount + MINIMUM_ELEMENT_PER_CORE - 1) / MINIMUM_ELEMENT_PER_CORE;
      
      // 限制最大核数不能超过硬件实际核数
      if (blockDim > coreNum) {
        blockDim = coreNum;
      }
      // 兜底：如果算出来是0（比如数据量极小），至少要用1个核
      if (blockDim == 0) {
        blockDim = 1;
      }

      uint32_t dataBlockSize = DATA_BLOCK; 
      // UB 计算保持不变
      uint32_t usableUbSize = uint32_t(ubSize - RESERVERD_UB_SIZE - sizeof(FloorModTilingData)) / ubDivider;
      usableUbSize = usableUbSize / dataBlockSize * dataBlockSize;

      // 数据切分逻辑
      uint64_t perCoreDataCount = elementCount / blockDim;
      // 对齐处理：保证每个核处理的数据量是 64 的倍数（除了最后一个）
      perCoreDataCount = perCoreDataCount / DATA_BLOCK * DATA_BLOCK;
      
      // 如果对齐后 perCoreDataCount 变为 0（说明数据太少不足以对齐），强制给一点或者由尾块处理逻辑接管
      // 但由于我们调大了 MINIMUM_ELEMENT_PER_CORE (2048)，这里通常不会为 0
      
      uint64_t tempTailDataCount = elementCount - perCoreDataCount * blockDim;
      uint64_t tailDataCoreNum = 0;
      uint64_t lastCoreDataCount = 0;

      // 重新平衡逻辑：如果尾块太大，需要重新分配给部分核
      // 这里保持你原本的逻辑即可，或者使用更标准的均分策略
      // 你原本的逻辑是：
      tailDataCoreNum = tempTailDataCount / DATA_BLOCK; 
      // 这里的 tailDataCoreNum 含义似乎是“有多少个 block 是尾部数据”？
      // 通常逻辑是：前 tailDataCoreNum 个核多处理一个 Block
      
      // 注意：上面的计算逻辑有点奇怪。
      // 标准逻辑通常是：
      // total = 100, cores = 3
      // avg = 33, rem = 1
      // core 0: 34, core 1: 33, core 2: 33
      
      // 鉴于你不想改内容，只改核数启动逻辑，上面的 MINIMUM_ELEMENT_PER_CORE 修改是最关键的。
      // 下面这行维持原样，虽然逻辑有点特别，但它是基于 blockDim 算出来的
      lastCoreDataCount = perCoreDataCount + tempTailDataCount % DATA_BLOCK;

      tilingData.usableUbSize = usableUbSize;
      tilingData.needCoreNum = blockDim;
      tilingData.totalDataCount = elementCount;
      tilingData.perCoreDataCount = perCoreDataCount;
      tilingData.tailDataCoreNum = tailDataCoreNum;
      tilingData.lastCoreDataCount = lastCoreDataCount;
    }
};

} // namespace FloorModNs

using namespace FloorModNs;

namespace optiling {

struct FloorModCompileInfo {
    int32_t totalCoreNum = 0;
    int64_t ubSize = 0;
    bool isRegbase = false;
};

constexpr uint64_t WORK_SPACE_SIZE = 32 * 1024 * 1024;

static ge::graphStatus TilingPrepare4FloorModTiling(gert::TilingParseContext* context)
{
    auto compileInfo = context->GetCompiledInfo<FloorModCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    auto platformInfo = context->GetPlatformInfo();
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->totalCoreNum = ascendcPlatform.GetCoreNumAiv();
    auto socVersion = ascendcPlatform.GetSocVersion();
    compileInfo->isRegbase = (socVersion == platform_ascendc::SocVersion::ASCEND910_95) ? true : false;
    uint64_t ubSizePlatForm;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatForm);
    compileInfo->ubSize = static_cast<int64_t>(ubSizePlatForm);
    OP_CHECK_IF(
        (compileInfo->totalCoreNum <= 0 || compileInfo->ubSize <= 0),
        OP_LOGE(
            context, "FloorMod GetHardwareInfo Failed, vectorCoreNum:%d, ubSize:%ld.", compileInfo->totalCoreNum,
            compileInfo->ubSize),
        return ge::GRAPH_FAILED);
    OP_LOGD(context, "Get totalCoreNum:%d, ubSize:%ld", compileInfo->totalCoreNum, compileInfo->ubSize);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus FloorModTilingForGe(gert::TilingContext* tilingContext)
{
    OP_CHECK_IF(tilingContext == nullptr, OP_LOGE("FloorModTiling", "tiling context is nullptr"), return ge::GRAPH_FAILED);
    OP_LOGD(tilingContext, "Entering FloorModTilingForGe");
    auto compileInfo = reinterpret_cast<const FloorModCompileInfo*>(tilingContext->GetCompileInfo());
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext, compileInfo);

    auto tempInputDesc = tilingContext->GetInputDesc(0);
    OP_CHECK_IF(tempInputDesc == nullptr, OP_LOGE(tilingContext, "InputDesc == nullptr"), return ge::GRAPH_FAILED);
    const gert::StorageShape* shape = tilingContext->GetInputShape(0);
    OP_CHECK_IF(shape == nullptr, OP_LOGE(tilingContext, "InputShape == nullptr"), return ge::GRAPH_FAILED);

    FloorModNs::FloorModTilingData* tilingData = tilingContext->GetTilingData<FloorModNs::FloorModTilingData>();
    
    uint32_t D_T_X1 = FLOOR_MOD_TPL_FP32;
    uint32_t D_T_X2 = FLOOR_MOD_TPL_FP32;
    uint32_t D_T_Y = FLOOR_MOD_TPL_FP32;
    ge::DataType dtype_x = tilingContext->GetInputDesc(0)->GetDataType();
    
    uint32_t ubDivider = 50; 

    if (dtype_x == ge::DataType::DT_FLOAT) {
        D_T_X1 = FLOOR_MOD_TPL_FP32;
        D_T_X2 = FLOOR_MOD_TPL_FP32;
        D_T_Y = FLOOR_MOD_TPL_FP32;
        ubDivider = 50;
    } else if(dtype_x == ge::DataType::DT_FLOAT16) {
        D_T_X1 = FLOOR_MOD_TPL_FP16;
        D_T_X2 = FLOOR_MOD_TPL_FP16;
        D_T_Y = FLOOR_MOD_TPL_FP16;
        ubDivider = 46;
    } else if(dtype_x == ge::DataType::DT_BF16) {
        D_T_X1 = FLOOR_MOD_TPL_BF16;
        D_T_X2 = FLOOR_MOD_TPL_BF16;
        D_T_Y = FLOOR_MOD_TPL_BF16;
        ubDivider = 46;
    } else if(dtype_x == ge::DataType::DT_INT32) {
        D_T_X1 = FLOOR_MOD_TPL_INT32;
        D_T_X2 = FLOOR_MOD_TPL_INT32;
        D_T_Y = FLOOR_MOD_TPL_INT32;
        ubDivider = 66; 
    }

    FloorModNs::FloorModTiling::FloorModCommonTiling<gert::Shape>(
        shape->GetStorageShape(), 
        *tilingData, 
        compileInfo->totalCoreNum, 
        compileInfo->ubSize, 
        ubDivider
    );

    tilingContext->SetBlockDim(tilingData->needCoreNum);
    
    const uint64_t tilingKey = GET_TPL_TILING_KEY(D_T_X1,D_T_X2, D_T_Y);
    
    tilingContext->SetTilingKey(tilingKey);
    size_t* workspaces = tilingContext->GetWorkspaceSizes(1);
    if (workspaces != nullptr) {
        workspaces[0] = WORK_SPACE_SIZE;
    }
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(FloorMod).Tiling(FloorModTilingForGe).TilingParse<FloorModCompileInfo>(TilingPrepare4FloorModTiling);

} // namespace optiling