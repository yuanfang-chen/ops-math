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
 * \file div_mod_tiling.cpp
 * \brief DivMod 算子的 Host 侧 Tiling 计算。
 *
 * 职责：
 *   1. 获取硬件平台信息（core 数、UB 大小）。
 *   2. 获取输入 shape 和 dtype，校验 x.shape == y.shape。
 *   3. 将总元素数对齐后均分到多个 AICore，填充 DivModTilingData。
 *   4. 根据 dtype 设置 tiling key（FP32 / FP16）。
 */

#include "log/log.h"
#include "util/math_util.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "../op_kernel/div_mod_tiling_data.h"
#include "../op_kernel/div_mod_tiling_key.h"

namespace optiling {

using namespace Ops::Math::OpTiling;

const uint32_t BLOCK_DIM = 8;           // 使用 8 个 AICore
const int64_t TILE_NUM = 8;             // 预留 tile 数（Kernel 侧自行计算）
const uint32_t WS_SYS_SIZE = 16U * 1024U * 1024U;  // workspace 大小

struct DivModCompileInfo {};

/**
 * @brief 获取硬件平台信息：AICore 数量和 UB 大小。
 */
static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

/**
 * @brief 获取输入 shape 信息，校验同形，计算总元素数和数据类型。
 * @param totalLength  [out] 输出总元素数
 * @param dataType     [out] 数据类型（DT_FLOAT 或 DT_FLOAT16）
 */
static ge::graphStatus GetShapeInfo(gert::TilingContext* context, int64_t& totalLength, ge::DataType& dataType)
{
    auto inputX = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputX);
    auto inputY = context->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputY);

    auto shapeX = EnsureNotScalar(inputX->GetStorageShape());
    auto shapeY = EnsureNotScalar(inputY->GetStorageShape());
    auto rankX = static_cast<int64_t>(shapeX.GetDimNum());
    auto rankY = static_cast<int64_t>(shapeY.GetDimNum());

    // 校验 x.shape == y.shape
    OP_CHECK_IF(rankX != rankY, OP_LOGE(context, "DivMod: x and y must have same rank"), return ge::GRAPH_FAILED);
    totalLength = 1;
    for (int64_t i = 0; i < rankX; i++) {
        OP_CHECK_IF(shapeX.GetDim(i) != shapeY.GetDim(i),
                    OP_LOGE(context, "DivMod: x and y must have same shape"), return ge::GRAPH_FAILED);
        totalLength *= shapeX.GetDim(i);
    }

    // 获取数据类型
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    dataType = inputDesc->GetDataType();
    const std::set<ge::DataType> supportedDtype = {ge::DT_FLOAT, ge::DT_FLOAT16};
    if (supportedDtype.count(dataType) == 0) {
        OP_LOGE(context, "DivMod: unsupported dtype, only float32 and float16 are supported");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

/**
 * @brief 设置 workspace 大小。
 */
static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

/**
 * @brief DivMod 的 Tiling 主函数。
 *
 * 将总元素数按 32B 对齐后均分到 BLOCK_DIM 个 core：
 *   - formerNum 个 core 各分 formerLength 个元素
 *   - tailNum 个 core 各分 tailLength 个元素
 */
static ge::graphStatus DivModTilingFunc(gert::TilingContext* context)
{
    uint64_t ubSize;
    int64_t coreNum;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);

    int64_t totalLength = 0;
    ge::DataType dataType = ge::DT_FLOAT;
    OP_CHECK_IF(
        GetShapeInfo(context, totalLength, dataType) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetShapeInfo error"), return ge::GRAPH_FAILED);

    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"), return ge::GRAPH_FAILED);

    // 填充 tiling 数据
    DivModTilingData* tiling = context->GetTilingData<DivModTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(
        memset_s(tiling, sizeof(DivModTilingData), 0, sizeof(DivModTilingData)) != EOK,
        OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);

    uint32_t typeSize = (dataType == ge::DT_FLOAT16) ? 2 : 4;
    uint32_t alignNum = 32 / typeSize;  // 32B 对齐粒度（fp32=8, fp16=16）
    uint32_t totalLengthAligned = ((totalLength + alignNum - 1) / alignNum) * alignNum;

    tiling->formerNum = (totalLengthAligned / alignNum) % BLOCK_DIM;
    tiling->tailNum = BLOCK_DIM - tiling->formerNum;
    tiling->formerLength = ((totalLengthAligned / BLOCK_DIM + alignNum - 1) / alignNum) * alignNum;
    tiling->tailLength = (totalLengthAligned / BLOCK_DIM / alignNum) * alignNum;
    tiling->alignNum = alignNum;
    tiling->totalLength = totalLength;
    tiling->tileNum = TILE_NUM;

    // 设置 block 维度和 tiling key
    context->SetBlockDim(BLOCK_DIM);
    if (dataType == ge::DT_FLOAT) {
        context->SetTilingKey(GET_TPL_TILING_KEY(DIV_MOD_TPL_SCH_MODE_FP32));
    } else if (dataType == ge::DT_FLOAT16) {
        context->SetTilingKey(GET_TPL_TILING_KEY(DIV_MOD_TPL_SCH_MODE_FP16));
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForDivMod([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(DivMod).Tiling(DivModTilingFunc).TilingParse<DivModCompileInfo>(TilingParseForDivMod);
} // namespace optiling
