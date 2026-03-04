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
 * \file hard_swish_v2_tiling.cpp
 * \brief HardSwishV2 Tiling实现
 */
#include "log/log.h"
#include "util/math_util.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "../op_kernel/hard_swish_v2_tiling_data.h"
#include "../op_kernel/hard_swish_v2_tiling_key.h"

namespace optiling {

using namespace Ops::Math::OpTiling;

constexpr uint32_t BLOCK_SIZE = 32;
constexpr uint32_t BUFFER_NUM = 2;
constexpr uint32_t WS_SYS_SIZE = 16U * 1024U * 1024U;

struct HardSwishV2CompileInfo {};

// 获取平台信息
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

// 获取Shape和Dtype信息
static ge::graphStatus GetShapeAttrsInfo(gert::TilingContext* context, int64_t& totalLength, ge::DataType& dataType)
{
    auto inputX = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputX);
    (void)EnsureNotScalar(inputX->GetStorageShape());

    totalLength = inputX->GetOriginShape().GetShapeSize();

    const std::set<ge::DataType> supportedDtype = {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16};
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    dataType = inputDesc->GetDataType();
    if (supportedDtype.count(dataType) == 0) {
        OP_LOGE(context, "HardSwishV2: unsupported dtype, only support FLOAT, FLOAT16 and BF16");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

// Tiling分发入口
static ge::graphStatus HardSwishV2TilingFunc(gert::TilingContext* context)
{
    // 1. 获取平台信息
    uint64_t ubSize = 0;
    int64_t coreNum = 0;
    OP_CHECK_IF(GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);

    // 2. 获取Shape和Dtype信息
    int64_t totalLength = 0;
    ge::DataType dataType;
    OP_CHECK_IF(GetShapeAttrsInfo(context, totalLength, dataType) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetShapeAttrsInfo error"), return ge::GRAPH_FAILED);

    // 3. 设置Workspace
    OP_CHECK_IF(GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetWorkspaceSize error"), return ge::GRAPH_FAILED);

    HardSwishV2TilingData* tiling = context->GetTilingData<HardSwishV2TilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(memset_s(tiling, sizeof(HardSwishV2TilingData), 0, sizeof(HardSwishV2TilingData)) != EOK,
                OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);

    // 处理空输入
    if (totalLength <= 0) {
        context->SetBlockDim(1);
        context->SetTilingKey(static_cast<uint64_t>(HardSwishV2TilingKey::TILING_KEY_FLOAT));
        return ge::GRAPH_SUCCESS;
    }

    // 获取数据类型长度
    uint32_t typeLength = 0;
    ge::TypeUtils::GetDataTypeLength(dataType, typeLength);
    if (typeLength == 0) {
        OP_LOGE(context, "typeLength is 0");
        return ge::GRAPH_FAILED;
    }

    // 计算tiling参数
    uint64_t inputBytes = static_cast<uint64_t>(typeLength);
    uint64_t totalBytes = static_cast<uint64_t>(totalLength) * inputBytes;

    // 计算核数
    uint64_t blocksTotal = (totalBytes + BLOCK_SIZE - 1ULL) / BLOCK_SIZE;
    uint64_t usedCoreNum = std::min(static_cast<uint64_t>(coreNum), blocksTotal);
    if (usedCoreNum == 0ULL) usedCoreNum = 1ULL;

    // 计算大核和小核
    uint64_t avgBlocks = blocksTotal / usedCoreNum;
    uint32_t tailBlocks = static_cast<uint32_t>(blocksTotal % usedCoreNum);

    // 大核处理的数据量
    uint64_t bigCoreBlocks = avgBlocks + 1ULL;
    int64_t formerLength = static_cast<int64_t>(bigCoreBlocks * BLOCK_SIZE / inputBytes);
    int64_t formerNum = static_cast<int64_t>(tailBlocks);

    // 小核处理的数据量
    int64_t tailLength = static_cast<int64_t>(avgBlocks * BLOCK_SIZE / inputBytes);

    // 计算每个tile的数据量（基于UB大小）
    uint64_t ubDataNumber = 3ULL;  // 需要buffer的数量
    uint64_t tmp = ubSize / BLOCK_SIZE / BUFFER_NUM;
    uint32_t tileBlockNum = 1U;
    if (tmp > 0) {
        uint64_t tb = tmp / ubDataNumber;
        tileBlockNum = (tb == 0) ? 1U : static_cast<uint32_t>(tb);
    }

    uint32_t tileDataNum = static_cast<uint32_t>((static_cast<uint64_t>(tileBlockNum) * BLOCK_SIZE) / inputBytes);
    if (tileDataNum == 0U) tileDataNum = 1U;

    // 计算实际的最大核数据量（考虑大核或小核）
    int64_t maxCoreLength = (formerNum > 0) ? formerLength : tailLength;
    if (maxCoreLength <= 0) maxCoreLength = totalLength;

    // 限制tileDataNum不超过最大核处理的数据量
    if (maxCoreLength > 0 && tileDataNum > static_cast<uint32_t>(maxCoreLength)) {
        tileDataNum = static_cast<uint32_t>(maxCoreLength);
    }

    // 计算每个核上的tile数量（基于实际最大核的数据量）
    int64_t tileNum = 1;
    if (maxCoreLength > 0 && tileDataNum > 0) {
        tileNum = maxCoreLength / static_cast<int64_t>(tileDataNum);
        if (maxCoreLength % static_cast<int64_t>(tileDataNum) != 0) {
            tileNum += 1;
        }
    }
    if (tileNum == 0) tileNum = 1;

    // 计算最后一个tile的数据量
    int64_t tailDataNumVal = static_cast<int64_t>(tileDataNum);
    if (maxCoreLength > 0 && tileDataNum > 0) {
        tailDataNumVal = maxCoreLength % static_cast<int64_t>(tileDataNum);
        if (tailDataNumVal == 0) {
            tailDataNumVal = static_cast<int64_t>(tileDataNum);
        }
    }

    // 填充tiling数据
    tiling->totalLength = totalLength;
    tiling->tileNum = tileNum;
    tiling->tileDataNum = static_cast<int64_t>(tileDataNum);
    tiling->tailDataNum = tailDataNumVal;
    tiling->formerNum = formerNum;
    tiling->formerLength = formerLength;
    tiling->tailLength = tailLength;

    context->SetBlockDim(static_cast<uint32_t>(usedCoreNum));

    // 设置Tiling Key
    // 注意：每个数据类型编译成独立的 kernel 文件，每个文件内部都从 tiling key = 0 开始
    // 运行时框架会根据数据类型自动选择对应的 kernel 文件:
    // - DT_FLOAT -> HardSwishV2_float_high_performance.o (内部 tiling key = 0)
    // - DT_FLOAT16 -> HardSwishV2_half_high_performance.o (内部 tiling key = 0)
    // - DT_BF16 -> HardSwishV2_bfloat16_high_performance.o (内部 tiling key = 0)
    // 因此统一设置 tiling key = 0
    uint64_t tilingKey = 0;
    context->SetTilingKey(tilingKey);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForHardSwishV2([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

// Tiling注册
IMPL_OP_OPTILING(HardSwishV2).Tiling(HardSwishV2TilingFunc).TilingParse<HardSwishV2CompileInfo>(TilingParseForHardSwishV2);

} // namespace optiling
