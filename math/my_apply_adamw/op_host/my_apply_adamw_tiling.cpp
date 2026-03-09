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
 * \file my_apply_adamw_tiling.cpp
 * \brief AdamW 优化器 Tiling 实现
 */

#include "log/log.h"
#include "util/math_util.h"
#include "util/platform_util.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "../op_kernel/my_apply_adamw_tiling_data.h"
#include "../op_kernel/my_apply_adamw_tiling_key.h"
#include <cmath>

namespace optiling {

using namespace Ops::Math::OpTiling;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int32_t DIMS_LIMIT = 8;  // 支持最多 8 维
constexpr int64_t BUFFER_NUM_FP32 = 24;  // 4输入队列*2 + 3输出队列*2 + 10临时buffer
constexpr int64_t BUFFER_NUM_FP16 = 28;  // 24 + 4个FP32 buffer（混合精度）
constexpr int64_t TYPE_SIZE_FP32 = 4;
constexpr int64_t TYPE_SIZE_FP16 = 2;

struct MyApplyAdamwCompileInfo {};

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

// 获取属性和 shape 信息
static ge::graphStatus GetShapeAttrsInfo(gert::TilingContext* context, int64_t& totalIdx, ge::DataType& dataType)
{
    // 获取输入 shape 信息
    auto varShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, varShape);
    auto varStorageShape = EnsureNotScalar(varShape->GetStorageShape());
    
    // 验证所有输入 shape 一致
    for (int i = 1; i < 4; i++) {
        auto inputShape = context->GetInputShape(i);
        OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
        auto inputStorageShape = EnsureNotScalar(inputShape->GetStorageShape());
        
        OP_CHECK_IF(
            varStorageShape.GetDimNum() != inputStorageShape.GetDimNum(),
            OP_LOGE(context, "MyApplyAdamw: input shapes have different dimensions"),
            return ge::GRAPH_FAILED);
        
        for (size_t j = 0; j < varStorageShape.GetDimNum(); j++) {
            OP_CHECK_IF(
                varStorageShape.GetDim(j) != inputStorageShape.GetDim(j),
                OP_LOGE(context, "MyApplyAdamw: input shapes are not equal"),
                return ge::GRAPH_FAILED);
        }
    }
    
    // 检查维度限制
    OP_CHECK_IF(
        varStorageShape.GetDimNum() > DIMS_LIMIT,
        OP_LOGE(context, "MyApplyAdamw: input dimension %zu exceeds limit %d",
                varStorageShape.GetDimNum(), DIMS_LIMIT),
        return ge::GRAPH_FAILED);
    
    // 获取总元素数
    totalIdx = varStorageShape.GetShapeSize();
    OP_CHECK_IF(totalIdx <= 0, OP_LOGE(context, "MyApplyAdamw: total elements <= 0"), return ge::GRAPH_FAILED);
    
    // 获取数据类型
    const std::set<ge::DataType> supportedDtype = {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16};
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    dataType = inputDesc->GetDataType();
    
    OP_CHECK_IF(
        supportedDtype.count(dataType) == 0,
        OP_LOGE(context, "MyApplyAdamw: unsupported dtype %d", static_cast<int>(dataType)),
        return ge::GRAPH_FAILED);
    
    return ge::GRAPH_SUCCESS;
}

// 获取标量参数
static ge::graphStatus GetScalarParams(gert::TilingContext* context, 
                                       double& lr, double& beta1, double& beta2,
                                       double& eps, double& wd, int64_t& step)
{
    // 获取属性
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    
    // 获取 6 个标量参数
    lr = *attrs->GetAttrPointer<double>(0);      // learning_rate
    beta1 = *attrs->GetAttrPointer<double>(1);   // beta1
    beta2 = *attrs->GetAttrPointer<double>(2);   // beta2
    eps = *attrs->GetAttrPointer<double>(3);     // epsilon
    wd = *attrs->GetAttrPointer<double>(4);      // weight_decay
    step = *attrs->GetAttrPointer<int64_t>(5);  // step
    
    // 参数校验
    OP_CHECK_IF(lr <= 0, OP_LOGE(context, "learning_rate must > 0, got %f", lr), return ge::GRAPH_FAILED);
    OP_CHECK_IF(beta1 < 0 || beta1 >= 1, OP_LOGE(context, "beta1 must in [0, 1), got %f", beta1), return ge::GRAPH_FAILED);
    OP_CHECK_IF(beta2 < 0 || beta2 >= 1, OP_LOGE(context, "beta2 must in [0, 1), got %f", beta2), return ge::GRAPH_FAILED);
    OP_CHECK_IF(eps <= 0, OP_LOGE(context, "epsilon must > 0, got %f", eps), return ge::GRAPH_FAILED);
    OP_CHECK_IF(wd < 0, OP_LOGE(context, "weight_decay must >= 0, got %f", wd), return ge::GRAPH_FAILED);
    OP_CHECK_IF(step < 1, OP_LOGE(context, "step must >= 1, got %ld", step), return ge::GRAPH_FAILED);
    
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
static ge::graphStatus MyApplyAdamwTilingFunc(gert::TilingContext* context)
{
    // 1、获取平台运行信息
    uint64_t ubSize;
    int64_t coreNum;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"),
        return ge::GRAPH_FAILED);
    
    // 2、获取 shape、属性信息
    int64_t totalIdx;
    ge::DataType dataType;
    OP_CHECK_IF(
        GetShapeAttrsInfo(context, totalIdx, dataType) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetShapeAttrsInfo error"),
        return ge::GRAPH_FAILED);
    
    // 3、获取标量参数
    double lr, beta1, beta2, eps, wd;
    int64_t step;
    OP_CHECK_IF(
        GetScalarParams(context, lr, beta1, beta2, eps, wd, step) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetScalarParams error"),
        return ge::GRAPH_FAILED);
    
    // 4、获取 WorkspaceSize 信息
    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);
    
    // 5、计算偏差修正系数（Host 侧预计算）
    float biasCorrection1 = 1.0f - std::pow(beta1, static_cast<double>(step));
    float biasCorrection2 = 1.0f - std::pow(beta2, static_cast<double>(step));
    float stepSize = lr / biasCorrection1;
    float invBiasCorrection1 = 1.0f / biasCorrection1;
    float invBiasCorrection2 = 1.0f / biasCorrection2;
    
    // 6、设置 tiling 信息
    MyApplyAdamwTilingData* tiling = context->GetTilingData<MyApplyAdamwTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(
        memset_s(tiling, sizeof(MyApplyAdamwTilingData), 0, sizeof(MyApplyAdamwTilingData)) != EOK,
        OP_LOGE(context, "set tiling data error"),
        return ge::GRAPH_FAILED);
    
    // 多核切分
    tiling->totalNum = totalIdx;
    tiling->blockFactor = Ops::Base::CeilDiv(totalIdx, coreNum);
    int64_t usedCoreNum = Ops::Base::CeilDiv(totalIdx, tiling->blockFactor);
    
    // UB 切分
    // FP16/BF16 需要额外的 FP32 buffer
    // 注意：FP16/BF16 kernel 使用混合精度计算，临时buffer都是FP32，所以统一使用FP32大小计算
    int64_t typeSize = TYPE_SIZE_FP32;  // 统一使用 FP32 大小
    int64_t bufferNum = (dataType == ge::DT_FLOAT) ? BUFFER_NUM_FP32 : BUFFER_NUM_FP16;
    
    int64_t ubCanUse = static_cast<int64_t>(ubSize);
    int64_t ubBlockSize = Ops::Base::GetUbBlockSize(context);
    tiling->ubFactor = Ops::Base::FloorAlign(
        Ops::Base::FloorDiv((ubCanUse / typeSize), bufferNum),
        ubBlockSize);
    
    // 设置标量参数
    tiling->lr = lr;
    tiling->beta1 = beta1;
    tiling->beta2 = beta2;
    tiling->eps = eps;
    tiling->wd = wd;
    tiling->stepSize = stepSize;
    tiling->invBiasCorrection1 = invBiasCorrection1;
    tiling->invBiasCorrection2 = invBiasCorrection2;
    
    // 设置 BlockDim
    context->SetBlockDim(usedCoreNum);
    
    // 设置 TilingKey（根据 dtype）
    uint64_t tilingKey = 0;
    if (dataType == ge::DT_FLOAT) {
        tilingKey = GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_0);
    } else if (dataType == ge::DT_FLOAT16) {
        tilingKey = GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_1);
    } else if (dataType == ge::DT_BF16) {
        tilingKey = GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_2);
    } else {
        OP_LOGE(context, "unsupported dtype");
        return ge::GRAPH_FAILED;
    }
    context->SetTilingKey(tilingKey);
    
    OP_LOGD(context, "MyApplyAdamw tiling: totalNum=%ld, blockFactor=%ld, ubFactor=%ld, usedCoreNum=%ld, "
                     "lr=%f, beta1=%f, beta2=%f, eps=%f, wd=%f, step=%ld, stepSize=%f, invBiasCorrection1=%f, invBiasCorrection2=%f",
            totalIdx, tiling->blockFactor, tiling->ubFactor, usedCoreNum,
            lr, beta1, beta2, eps, wd, step, stepSize, invBiasCorrection1, invBiasCorrection2);
    
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForMyApplyAdamw([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

// tiling 注册入口
IMPL_OP_OPTILING(MyApplyAdamw)
    .Tiling(MyApplyAdamwTilingFunc)
    .TilingParse<MyApplyAdamwCompileInfo>(TilingParseForMyApplyAdamw);

} // namespace optiling
