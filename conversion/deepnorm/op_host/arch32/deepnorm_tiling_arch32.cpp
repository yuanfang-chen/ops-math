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
 * \file deepnorm_tiling_arch32.cpp
 * \brief
 */

#include "log/log.h"
#include "util/math_util.h"
#include "util/platform_util.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "../op_kernel/arch32/deepnorm_tilingdata.h"
#include "../op_kernel/arch32/deepnorm_tilingkey.h"

namespace optiling {

using namespace Ops::Math::OpTiling;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int32_t MAX_DIMS = 8;
constexpr int64_t BUFFER_NUM = 8;  // x, gx, x', mean, rstd, y, gamma, beta
constexpr int64_t TYPE_SIZE_FP32 = 4;

struct DeepnormCompileInfo {};

// 获取平台信息如ubSize, coreNum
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

// 获取shape和属性信息
static ge::graphStatus GetShapeAttrsInfo(gert::TilingContext* context,
                                          int64_t& totalElements,
                                          int64_t& a1Elements,
                                          int64_t& reduceElements,
                                          int64_t& a0Elements,
                                          float& alpha,
                                          float& epsilon)
{
    // 获取输入shape信息
    auto inputDescX = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDescX);
    auto inputDescGx = context->GetInputDesc(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDescGx);
    auto inputDescGamma = context->GetInputDesc(2);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDescGamma);
    auto inputDescBeta = context->GetInputDesc(3);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDescBeta);

    auto shapeX = context->GetInputShape(0)->GetStorageShape();
    auto shapeGx = context->GetInputShape(1)->GetStorageShape();
    auto shapeGamma = context->GetInputShape(2)->GetStorageShape();
    auto shapeBeta = context->GetInputShape(3)->GetStorageShape();

    // Shape校验
    OP_CHECK_IF(
        shapeX.GetDimNum() != shapeGx.GetDimNum(),
        OP_LOGE(context, "DeepNorm: x and gx rank mismatch: %zu vs %zu",
                shapeX.GetDimNum(), shapeGx.GetDimNum()),
        return ge::GRAPH_FAILED);

    OP_CHECK_IF(
        shapeGamma.GetDimNum() != shapeBeta.GetDimNum(),
        OP_LOGE(context, "DeepNorm: gamma and beta rank mismatch: %zu vs %zu",
                shapeGamma.GetDimNum(), shapeBeta.GetDimNum()),
        return ge::GRAPH_FAILED);

    OP_CHECK_IF(
        shapeX.GetDimNum() != shapeGamma.GetDimNum(),
        OP_LOGE(context, "DeepNorm: x and gamma rank mismatch: %zu vs %zu",
                shapeX.GetDimNum(), shapeGamma.GetDimNum()),
        return ge::GRAPH_FAILED);

    // 计算总元素数
    totalElements = shapeX.GetShapeSize();
    OP_CHECK_IF(totalElements == 0, OP_LOGE(context, "DeepNorm: totalElements is 0"), return ge::GRAPH_FAILED);

    // 3D抽象：根据beta/gamma的形状确定归约维度
    reduceElements = 1;
    a1Elements = 1;
    a0Elements = 1;

    for (size_t i = 0; i < shapeX.GetDimNum(); i++) {
        if (shapeGamma.GetDim(i) > 1) {
            // 归约维度
            reduceElements *= shapeGamma.GetDim(i);
        } else {
            // 不归约维度
            a1Elements *= shapeX.GetDim(i);
        }
    }

    // A0 = totalElements / (A1 * R)
    a0Elements = totalElements / (a1Elements * reduceElements);

    // 获取属性
    alpha = context->GetAttrs()->GetAttrPointer<float>(0) != nullptr ?
           *context->GetAttrs()->GetAttrPointer<float>(0) : 0.3f;
    epsilon = context->GetAttrs()->GetAttrPointer<float>(1) != nullptr ?
             *context->GetAttrs()->GetAttrPointer<float>(1) : 1e-6f;

    // 属性校验
    OP_CHECK_IF(
        alpha < 0.0f || alpha > 1.0f,
        OP_LOGE(context, "DeepNorm: alpha=%f is out of range [0, 1]", alpha),
        return ge::GRAPH_FAILED);

    OP_CHECK_IF(
        epsilon <= 0.0f,
        OP_LOGE(context, "DeepNorm: epsilon=%f must be > 0", epsilon),
        return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

// tiling 分发入口
static ge::graphStatus DeepnormTilingFunc(gert::TilingContext* context)
{
    // 1、获取平台运行信息
    uint64_t ubSize;
    int64_t coreNum;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"),
        return ge::GRAPH_FAILED);

    // 2、获取shape、属性信息
    int64_t totalElements;
    int64_t a1Elements;
    int64_t reduceElements;
    int64_t a0Elements;
    float alpha;
    float epsilon;
    OP_CHECK_IF(
        GetShapeAttrsInfo(context, totalElements, a1Elements, reduceElements, a0Elements, alpha, epsilon) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetShapeAttrsInfo error"),
        return ge::GRAPH_FAILED);

    // 3、获取WorkspaceSize信息
    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);

    // 4、设置tiling信息
    DeepnormTilingData* tiling = context->GetTilingData<DeepnormTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(
        memset_s(tiling, sizeof(DeepnormTilingData), 0, sizeof(DeepnormTilingData)) != EOK,
        OP_LOGE(context, "set tiling data error"),
        return ge::GRAPH_FAILED);

    tiling->totalElements = totalElements;
    tiling->a1Elements = a1Elements;
    tiling->reduceElements = reduceElements;
    tiling->a0Elements = a0Elements;
    tiling->alpha = alpha;
    tiling->epsilon = epsilon;

    // Phase 1: AR-全载模式，按照 A1 维度进行核切分
    tiling->blockFactor = Ops::Base::CeilDiv(a1Elements, coreNum);
    int64_t usedCoreNum = Ops::Base::CeilDiv(a1Elements, tiling->blockFactor);

    // 计算UB切分
    int64_t ubCanUse = static_cast<int64_t>(ubSize);
    int64_t ubBlockSize = Ops::Base::GetUbBlockSize(context);
    // 考虑最大同时使用的ub tensor数量：x, gx, x', mean, rstd, y, gamma, beta
    // Phase 1: AR-全载，A0=1，gamma/beta是标量
    tiling->ubFactor = Ops::Base::FloorAlign(Ops::Base::FloorDiv((ubCanUse / TYPE_SIZE_FP32), BUFFER_NUM), ubBlockSize);

    context->SetBlockDim(usedCoreNum);

    // Phase 1: 使用 AR-全载模板
    uint64_t tilingKey = GET_TPL_TILING_KEY(DEEPNORM_TPL_MODE_AR_FULLLOAD);
    context->SetTilingKey(tilingKey);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForDeepnorm([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

// tiling注册入口
IMPL_OP_OPTILING(Deepnorm).Tiling(DeepnormTilingFunc).TilingParse<DeepnormCompileInfo>(TilingParseForDeepnorm);
} // namespace optiling
