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
 * \file erf_custom_tiling.cpp
 * \brief
 */
 /**
 * This program is free software; you can redistribute it and/or modify it
 * under the terms of the CANN Open Software License Agreement Version 2.0.
 */
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "tiling_base/tiling_templates_registry.h"
#include "../op_kernel/erf_custom_tiling_data.h"
#include "../op_kernel/erf_custom_tiling_key.h"
#include "tiling/platform/platform_ascendc.h"
#include "graph/utils/type_utils.h"

namespace optiling {

constexpr uint32_t BLOCK_SIZE       = 32;
constexpr uint32_t BUFFER_NUM       = 2;
constexpr uint32_t WS_SYS_SIZE      = 0;

struct ErfCustomCompileInfo {};

static ge::graphStatus TilingParseForErfCustom([[maybe_unused]] gert::TilingParseContext* ctx)
{
    return (ctx == nullptr) ? ge::GRAPH_FAILED : ge::GRAPH_SUCCESS;
}

static ge::graphStatus ErfCustomTilingFunc(gert::TilingContext* context)
{
    /* 1. 获取 tiling 缓冲区并清零 */
    auto* tiling = context->GetTilingData<ErfCustomTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(memset_s(tiling, sizeof(*tiling), 0, sizeof(*tiling)) != EOK,
                OP_LOGE(context, "memset tiling failed"),
                return ge::GRAPH_FAILED);

    /* 2. 平台信息 */
    platform_ascendc::PlatformAscendC plat(context->GetPlatformInfo());
    uint64_t ubSize = 0;
    plat.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    int64_t coreNum = plat.GetCoreNumAiv();
    if (plat.GetSocVersion() == platform_ascendc::SocVersion::ASCEND910B)
        coreNum += plat.GetCoreNumVector();

    /* 3. 输入元素数 & 字节 */
    uint64_t elemNum = context->GetInputShape(0)->GetStorageShape().GetShapeSize();
    uint32_t typeLen = 0;
    ge::TypeUtils::GetDataTypeLength(context->GetInputDesc(0)->GetDataType(), typeLen);
    const uint64_t totalBytes = elemNum * typeLen;

    /* 4. buffer 条数 -> 每块 UB 元素数 */
    uint32_t bufferCnt = (typeLen == 4) ? 5 : 8;          // 仅示例，可改
    const uint64_t ubPartBytes   = ubSize / bufferCnt;
    const uint64_t ubPartBlocks  = ubPartBytes / BLOCK_SIZE;
    const uint32_t ubPartElemNum = (ubPartBlocks * BLOCK_SIZE) / typeLen;

    /* 5. 核数裁剪 */
    uint64_t alignBytes = ((totalBytes + BLOCK_SIZE - 1) / BLOCK_SIZE) * BLOCK_SIZE;
    if (ubPartElemNum >= elemNum) coreNum = 1;
    else
        coreNum = std::min<uint64_t>(coreNum, alignBytes / BLOCK_SIZE);

    /* 6. 大小核 & tail 计算（复用你的逻辑） */
    uint64_t blocksPerCore = (alignBytes / BLOCK_SIZE) / coreNum;
    uint32_t tailBlocks    = (alignBytes / BLOCK_SIZE) % coreNum;

    uint32_t smallElemNum = blocksPerCore * BLOCK_SIZE / typeLen;
    uint32_t bigElemNum   = (blocksPerCore + 1) * BLOCK_SIZE / typeLen;

    uint32_t loopS = (smallElemNum + ubPartElemNum - 1) / ubPartElemNum;
    uint32_t loopB = (bigElemNum   + ubPartElemNum - 1) / ubPartElemNum;

    uint32_t tailNumS = smallElemNum - (loopS - 1) * ubPartElemNum;
    uint32_t tailNumB = bigElemNum   - (loopB - 1) * ubPartElemNum;

    /* 7. 写回 tiling 结构 */
    tiling->set_smallCoreDataNum(smallElemNum);
    tiling->set_bigCoreDataNum(bigElemNum);
    tiling->set_ubPartDataNum(ubPartElemNum);
    tiling->set_smallCoreTailDataNum(tailNumS ? tailNumS : ubPartElemNum);
    tiling->set_bigCoreTailDataNum(tailNumB ? tailNumB : ubPartElemNum);
    tiling->set_smallCoreLoopNum(loopS);
    tiling->set_bigCoreLoopNum(loopB);
    tiling->set_tailBlockNum(tailBlocks);

    /* 8. workspace / key / blockdim */
    size_t* ws = context->GetWorkspaceSizes(1);
    ws[0] = WS_SYS_SIZE;   // 无 user workspace

    context->SetTilingKey(GET_TPL_TILING_KEY(0));
    context->SetBlockDim(coreNum);
    return ge::GRAPH_SUCCESS;
}

/* 9. 注册入口 */
IMPL_OP_OPTILING(ErfCustom)
    .Tiling(ErfCustomTilingFunc)
    .TilingParse<ErfCustomCompileInfo>(TilingParseForErfCustom);

}  // namespace optiling