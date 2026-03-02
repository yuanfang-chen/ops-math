/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of the
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * You may not use the file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file my_apply_adam_w_tiling_arch35.cpp
 * \brief MyApplyAdamW tiling implementation for arch35
 */

#include <iostream>
#include <graph/utils/type_utils.h>

#include "tiling/platform/platform_ascendc.h"
#include "register/op_impl_registry.h"
#include "register/tilingdata_base.h"
#include "op_host/tiling_util.h"
#include "log/log.h"
#include "my_apply_adam_w_tiling_arch35.h"

using namespace ge;

namespace optiling {

constexpr size_t SYS_WORKSPACE_SIZE = 16777216;  // 16MB
constexpr int64_t UB_SIZE = 128 * 1024;           // 128KB
constexpr int64_t MIN_BLOCK_SIZE = 1024;          // 最小块大小

// Tiling 数据结构定义
BEGIN_TILING_DATA_DEF(MyApplyAdamWTilingData)
    TILING_DATA_FIELD_DEF(int64_t, totalNum);        // 总元素数
    TILING_DATA_FIELD_DEF(int64_t, blockFactor);     // 每个核处理的元素数
    TILING_DATA_FIELD_DEF(int64_t, ubFactor);        // 每次 UB 处理的元素数
    TILING_DATA_FIELD_DEF(float, lr);                // 学习率
    TILING_DATA_FIELD_DEF(float, beta1);             // 一阶矩衰减率
    TILING_DATA_FIELD_DEF(float, beta2);             // 二阶矩衰减率
    TILING_DATA_FIELD_DEF(float, epsilon);           // 数值稳定性常数
    TILING_DATA_FIELD_DEF(float, weightDecay);       // 权重衰减系数
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(MyApplyAdamW, MyApplyAdamWTilingData)

class MyApplyAdamWTiling {
public:
    explicit MyApplyAdamWTiling(gert::TilingContext* context) : tilingContext(context) {}
    
    ge::graphStatus RunTiling();

private:
    ge::graphStatus CheckDtype();
    ge::graphStatus CheckShape();
    ge::graphStatus CheckAttrs();
    ge::graphStatus CalcTilingParams();

private:
    gert::TilingContext* tilingContext;
    ge::DataType dtype = ge::DT_FLOAT;
    int64_t totalNum = 0;
    float lr = 0.001f;
    float beta1 = 0.9f;
    float beta2 = 0.999f;
    float epsilon = 1e-8f;
    float weightDecay = 0.01f;
};

ge::graphStatus MyApplyAdamWTiling::CheckDtype()
{
    auto varDesc = tilingContext->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext, varDesc);
    auto mDesc = tilingContext->GetInputDesc(1);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext, mDesc);
    auto vDesc = tilingContext->GetInputDesc(2);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext, vDesc);
    auto gradDesc = tilingContext->GetInputDesc(3);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext, gradDesc);
    
    auto varDtype = varDesc->GetDataType();
    auto mDtype = mDesc->GetDataType();
    auto vDtype = vDesc->GetDataType();
    auto gradDtype = gradDesc->GetDataType();
    
    // 检查所有输入的 dtype 是否一致
    OP_CHECK_IF(varDtype != mDtype, 
        OP_LOGE(tilingContext->GetNodeName(), "dtype of var[%s] and m[%s] are not same",
            ge::TypeUtils::DataTypeToSerialString(varDtype).c_str(),
            ge::TypeUtils::DataTypeToSerialString(mDtype).c_str()),
        return ge::GRAPH_FAILED);
    
    OP_CHECK_IF(varDtype != vDtype,
        OP_LOGE(tilingContext->GetNodeName(), "dtype of var[%s] and v[%s] are not same",
            ge::TypeUtils::DataTypeToSerialString(varDtype).c_str(),
            ge::TypeUtils::DataTypeToSerialString(vDtype).c_str()),
        return ge::GRAPH_FAILED);
    
    OP_CHECK_IF(varDtype != gradDtype,
        OP_LOGE(tilingContext->GetNodeName(), "dtype of var[%s] and grad[%s] are not same",
            ge::TypeUtils::DataTypeToSerialString(varDtype).c_str(),
            ge::TypeUtils::DataTypeToSerialString(gradDtype).c_str()),
        return ge::GRAPH_FAILED);
    
    // 检查是否支持的数据类型
    if (varDtype != ge::DT_FLOAT && varDtype != ge::DT_FLOAT16 && varDtype != ge::DT_BF16) {
        OP_LOGE(tilingContext->GetNodeName(), "dtype only support fp32, fp16, bf16, got %s",
            ge::TypeUtils::DataTypeToSerialString(varDtype).c_str());
        return ge::GRAPH_FAILED;
    }
    
    dtype = varDtype;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MyApplyAdamWTiling::CheckShape()
{
    auto varStorageShape = tilingContext->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext, varStorageShape);
    auto mStorageShape = tilingContext->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext, mStorageShape);
    auto vStorageShape = tilingContext->GetInputShape(2);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext, vStorageShape);
    auto gradStorageShape = tilingContext->GetInputShape(3);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext, gradStorageShape);
    
    const gert::Shape& varShape = EnsureNotScalar(varStorageShape->GetStorageShape());
    const gert::Shape& mShape = EnsureNotScalar(mStorageShape->GetStorageShape());
    const gert::Shape& vShape = EnsureNotScalar(vStorageShape->GetStorageShape());
    const gert::Shape& gradShape = EnsureNotScalar(gradStorageShape->GetStorageShape());
    
    // 检查所有输入的 shape 是否一致
    OP_CHECK_IF(varShape != mShape,
        OP_LOGE(tilingContext->GetNodeName(), "shape of var and m are not same"),
        return ge::GRAPH_FAILED);
    
    OP_CHECK_IF(varShape != vShape,
        OP_LOGE(tilingContext->GetNodeName(), "shape of var and v are not same"),
        return ge::GRAPH_FAILED);
    
    OP_CHECK_IF(varShape != gradShape,
        OP_LOGE(tilingContext->GetNodeName(), "shape of var and grad are not same"),
        return ge::GRAPH_FAILED);
    
    // 计算总元素数
    totalNum = 1;
    for (size_t i = 0; i < varShape.GetDimNum(); i++) {
        totalNum *= varShape.GetDim(i);
    }
    
    if (totalNum == 0) {
        OP_LOGE(tilingContext->GetNodeName(), "total elements is 0");
        return ge::GRAPH_FAILED;
    }
    
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MyApplyAdamWTiling::CheckAttrs()
{
    // 获取属性
    auto attrs = tilingContext->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext, attrs);
    
    // lr 是必需的
    const float* lrPtr = attrs->GetAttrPointer<float>(0);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext, lrPtr);
    lr = *lrPtr;
    
    // 检查 lr > 0
    OP_CHECK_IF(lr <= 0,
        OP_LOGE(tilingContext->GetNodeName(), "lr must be positive, got %f", lr),
        return ge::GRAPH_FAILED);
    
    // beta1 是可选的，默认 0.9
    const float* beta1Ptr = attrs->GetAttrPointer<float>(1);
    if (beta1Ptr != nullptr) {
        beta1 = *beta1Ptr;
    }
    OP_CHECK_IF(beta1 < 0 || beta1 >= 1,
        OP_LOGE(tilingContext->GetNodeName(), "beta1 must be in [0, 1), got %f", beta1),
        return ge::GRAPH_FAILED);
    
    // beta2 是可选的，默认 0.999
    const float* beta2Ptr = attrs->GetAttrPointer<float>(2);
    if (beta2Ptr != nullptr) {
        beta2 = *beta2Ptr;
    }
    OP_CHECK_IF(beta2 < 0 || beta2 >= 1,
        OP_LOGE(tilingContext->GetNodeName(), "beta2 must be in [0, 1), got %f", beta2),
        return ge::GRAPH_FAILED);
    
    // epsilon 是可选的，默认 1e-8
    const float* epsilonPtr = attrs->GetAttrPointer<float>(3);
    if (epsilonPtr != nullptr) {
        epsilon = *epsilonPtr;
    }
    OP_CHECK_IF(epsilon <= 0,
        OP_LOGE(tilingContext->GetNodeName(), "epsilon must be positive, got %f", epsilon),
        return ge::GRAPH_FAILED);
    
    // weight_decay 是可选的，默认 0.01
    const float* weightDecayPtr = attrs->GetAttrPointer<float>(4);
    if (weightDecayPtr != nullptr) {
        weightDecay = *weightDecayPtr;
    }
    OP_CHECK_IF(weightDecay < 0,
        OP_LOGE(tilingContext->GetNodeName(), "weight_decay must be non-negative, got %f", weightDecay),
        return ge::GRAPH_FAILED);
    
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MyApplyAdamWTiling::CalcTilingParams()
{
    auto compileInfo = reinterpret_cast<const MyApplyAdamWCompileInfo*>(tilingContext->GetCompileInfo());
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext, compileInfo);
    
    int64_t coreNum = compileInfo->coreNum;
    int64_t ubSize = compileInfo->ubSize;
    
    // 计算每个元素的大小
    int64_t dtypeSize = 4;  // 默认 fp32
    if (dtype == ge::DT_FLOAT16 || dtype == ge::DT_BF16) {
        dtypeSize = 2;
    }
    
    // UB 切分策略
    // 需要容纳: var_in, m_in, v_in, grad_in (输入) + var_out, m_out, v_out (输出) + 5个临时缓冲区
    // 总共约 13 个缓冲区，每个 ubFactor 大小
    // UB 可用空间约为 ubSize，考虑对齐和预留空间
    int64_t availableUbSize = ubSize - 16 * 1024;  // 预留 16KB
    int64_t totalBufferCount = 13;  // 输入4 + 输出3 + 临时5 + 1
    int64_t ubFactor = availableUbSize / (totalBufferCount * dtypeSize);
    
    // 对齐到 32 字节
    int64_t alignFactor = 32 / dtypeSize;
    ubFactor = (ubFactor / alignFactor) * alignFactor;
    
    // 限制 ubFactor 最大值为总元素数
    ubFactor = std::min(ubFactor, totalNum);
    
    // 计算核数
    // 每个核至少处理 MIN_BLOCK_SIZE 个元素
    int64_t usedCoreNum = std::min(coreNum, (totalNum + MIN_BLOCK_SIZE - 1) / MIN_BLOCK_SIZE);
    usedCoreNum = std::max(usedCoreNum, 1L);
    
    // 计算每个核处理的元素数
    int64_t blockFactor = (totalNum + usedCoreNum - 1) / usedCoreNum;
    
    // 填充 Tiling 数据
    auto tilingData = tilingContext->GetTilingData<MyApplyAdamWTilingData>();
    OP_CHECK_IF(tilingData == nullptr,
        OP_LOGE(tilingContext->GetNodeName(), "Get TilingData failed"),
        return ge::GRAPH_FAILED);
    
    tilingData->set_totalNum(totalNum);
    tilingData->set_blockFactor(blockFactor);
    tilingData->set_ubFactor(ubFactor);
    tilingData->set_lr(lr);
    tilingData->set_beta1(beta1);
    tilingData->set_beta2(beta2);
    tilingData->set_epsilon(epsilon);
    tilingData->set_weightDecay(weightDecay);
    
     // 根据数据规模设置 Tiling 场景的 Tiling Key
     uint64_t dataTypeKey = 1;  // 默认 fp32
     if (dtype == ge::DT_FLOAT16) {
         dataTypeKey = 0;
     } else if (dtype == ge::DT_BF16) {
         dataTypeKey = 2;
     }
     
     // 根据数据规模选择 Tiling 场景
     uint64_t sizeSceneKey = 1;  // 默认中等规模
     if (totalNum < 1024) {
         sizeSceneKey = 0;  // 小规模
     } else if (totalNum >= 1048576) {
         sizeSceneKey = 2;  // 大规模
     }
     
     // 组合 Tiling Key: 低32位为数据类型(key)，高32位为场景类型
     uint64_t tilingKey = (sizeSceneKey << 32) | dataTypeKey;
     tilingContext->SetTilingKey(tilingKey);
    
    // 设置核数
    tilingContext->SetBlockDim(usedCoreNum);
    
    // 设置 workspace 大小
    size_t* currentWorkspace = tilingContext->GetWorkspaceSizes(1);
    currentWorkspace[0] = SYS_WORKSPACE_SIZE;
    
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MyApplyAdamWTiling::RunTiling()
{
    OP_LOGD(tilingContext->GetNodeName(), "MyApplyAdamWTiling RunTiling enter.");
    
    OP_CHECK_IF(CheckDtype() == ge::GRAPH_FAILED,
        OP_LOGE(tilingContext->GetNodeName(), "CheckDtype failed"),
        return ge::GRAPH_FAILED);
    
    OP_CHECK_IF(CheckShape() == ge::GRAPH_FAILED,
        OP_LOGE(tilingContext->GetNodeName(), "CheckShape failed"),
        return ge::GRAPH_FAILED);
    
    OP_CHECK_IF(CheckAttrs() == ge::GRAPH_FAILED,
        OP_LOGE(tilingContext->GetNodeName(), "CheckAttrs failed"),
        return ge::GRAPH_FAILED);
    
    OP_CHECK_IF(CalcTilingParams() == ge::GRAPH_FAILED,
        OP_LOGE(tilingContext->GetNodeName(), "CalcTilingParams failed"),
        return ge::GRAPH_FAILED);
    
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingForMyApplyAdamW(gert::TilingContext* context)
{
    OP_LOGD(context->GetNodeName(), "TilingForMyApplyAdamW is running.");
    
    auto compileInfo = reinterpret_cast<const MyApplyAdamWCompileInfo*>(context->GetCompileInfo());
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    
    MyApplyAdamWTiling tiling(context);
    return tiling.RunTiling();
}

static ge::graphStatus TilingPrepareForMyApplyAdamW(gert::TilingParseContext* context)
{
    auto compileInfoPtr = context->GetCompiledInfo<MyApplyAdamWCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfoPtr);
    
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    compileInfoPtr->coreNum = ascendcPlatform.GetCoreNumAiv();
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfoPtr->ubSize);
    
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(MyApplyAdamW)
    .Tiling(TilingForMyApplyAdamW)
    .TilingParse<MyApplyAdamWCompileInfo>(TilingPrepareForMyApplyAdamW);

} // namespace optiling