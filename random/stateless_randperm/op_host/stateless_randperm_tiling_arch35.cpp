/**
 * This program is free software, you can redistribute it and/or modify it.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See LICENSE in the root of
 * the software repository for the full text of the License.
 */

/*!
 * \file stateless_randperm_tiling_arch35.cpp
 * \brief
 */

#include "platform/platform_infos_def.h"
#include "platform/platform_ascendc.h"
#include "op_common/op_host/util/platform_util.h"
#include "stateless_randperm_tiling_arch35.h"
using namespace ge;

namespace optiling{

static constexpr uint16_t IN_N_IDX = 0;
static constexpr uint16_t IN_SEED_IDX = 1;
static constexpr uint16_t IN_OFFSET_IDX = 2;
static constexpr uint16_t OUTPUT_IDX_Y = 0;
static constexpr uint16_t ATTR_LAYOUT_IDX = 0;
static constexpr uint16_t ATTR_TYPE_IDX = 1;

static const std::set<ge::DataType> STATELESS_RAND_PERM_SUPPORT_DTYPE = {
    ge::DT_INT64, ge::DT_INT32, ge::DT_INT16, ge::DT_UINT8, ge::DT_INT8,
    ge::DT_DOUBLE, /* ge::DT_FLOAT32, */ ge::DT_FLOAT16, ge::DT_BF16,
};

// 1、获取平台信息比如CoreNum、UB/L1/L0C资源大小
ge::graphStatus StatelessRandPermTiling::GetPlatformInfo()
{
    OP_LOGI(opName_, "StatelessRandPermTiling GetPlatformInfo.");
    auto compileInfo = static_cast<const StatelessRandPermCompileInfo*>(context_->GetCompileInfo());
    OP_CHECK_NULL_WITH_CONTEXT(context_, compileInfo);

    totalCoreNum_ = static_cast<int64_t>(compileInfo->totalCoreNum);
    ubSize_ = compileInfo->ubSize;
    OP_CHECK_IF((ubSize_ <= 0), OP_LOGE(opName_, "ub size is invalid."), return ge::GRAPH_FAILED);
    OP_LOGI(opName_, "StatelessRandPermTiling::GetPlatformInfo ubSize_=%d, totalCoreNum_=%d", ubSize_, totalCoreNum_);
    return ge::GRAPH_SUCCESS;
}

// 2、获取INPUT/OUTPUT/ATTR信息
ge::graphStatus StatelessRandPermTiling::GetShapeAttrsInfo()
{
    OP_LOGI(opName_, "StatelessRandPermTiling::GetShapeAttrsInfo begin.");
    OP_CHECK_IF(GetInputInfo(), 
        OP_LOGE(opName_, "GetInputInfo failed!"), return ge::GRAPH_FAILED);
    
    OP_CHECK_IF(GetOutputInfo(), 
        OP_LOGE(opName_, "GetOutputInfo failed!"), return ge::GRAPH_FAILED);
    
    // OP_CHECK_IF(shapeSize_ != outputSize_,
    //     OP_LOGE(opName_, "shape size: %ld is not equal to out size: %ld.", shapeSize_, outputSize_), return ge::GRAPH_FAILED);

    OP_CHECK_IF(GetAttrInfo(), 
        OP_LOGE(opName_, "GetAttrInfo failed!"), return ge::GRAPH_FAILED);
    OP_LOGI(opName_, "StatelessRandPermTiling::GetShapeAttrsInfo end.");
    return ge::GRAPH_SUCCESS;
}

void StatelessRandPermTiling::SetTilingData()
{
}

void StatelessRandPermTiling::DoBlockTiling() 
{
}

// 3、计算数据切分TilingData
ge::graphStatus StatelessRandPermTiling::DoOpTiling()
{
    OP_LOGD(opName_, "StatelessRandPermTiling DoOpTiling.");

    return ge::GRAPH_SUCCESS;
}

// 4、计算高阶API的TilingData
ge::graphStatus StatelessRandPermTiling::DoLibApiTiling()
{
    return ge::GRAPH_SUCCESS;
}

// 5、计算TilingKey
uint64_t StatelessRandPermTiling::GetTilingKey() const
{
    uint64_t tilingKey = 1;
    return tilingKey;
}

// 6、计算Workspace 大小
ge::graphStatus StatelessRandPermTiling::GetWorkspaceSize()
{
    // workspaceSize_ = DEFAULT_WORKSPACE_SIZE;
    return ge::GRAPH_SUCCESS;
}

// 7、保存Tiling数据
ge::graphStatus StatelessRandPermTiling::PostTiling()
{
    auto workspaces = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspaces);
    workspaces[0] = workspaceSize_;
    context_->SetBlockDim(blockNum_);
    context_->SetScheduleMode(1);
    return ge::GRAPH_SUCCESS;
}

// 输出 Tiling 信息
void StatelessRandPermTiling::DumpTilingInfo()
{
    std::ostringstream info;
    info << "ubSize: " << ubSize_;
    info << "totalCoreNum: " << totalCoreNum_;
    info << "blockNum: " << blockNum_;
    info << "perCoreHandleRandom:" << perCoreHandleRandom_;
    OP_LOGI(opName_, "%s", info.str().c_str());
}

template <typename T>
ge::graphStatus StatelessRandPermTiling::GetIntValue(const gert::Tensor *constTensor, gert::Shape &constShape)
{
    OP_LOGI(opName_, "StatelessRandPermTiling::GetIntValue begin.");
    const T *constValue = constTensor->GetData<T>();
    OP_CHECK_NULL_WITH_CONTEXT(context_, constValue);
    OP_LOGD(opName_, "StatelessRandPermTiling::GetIntValue constValue=%d.", constValue[0]);
    const size_t constNum = constTensor->GetShapeSize();
    constShape.SetDimNum(0);
    for (size_t i = 0; i < constNum; ++i) {
        constShape.AppendDim(constValue[i]);
    }
    OP_LOGI(opName_, "StatelessRandPermTiling::GetIntValue constNum=%d", constNum);
    return ge::GRAPH_SUCCESS;
}

// INPUT
ge::graphStatus StatelessRandPermTiling::GetInputInfo()
{
    OP_LOGI(opName_, "StatelessRandPermTiling::GetInputInfo begin.");
    
    // 校验 N 的类型
    auto nDesc = context_->GetRequiredInputDesc(IN_N_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, nDesc);
    auto nDtype = nDesc->GetDataType();
    OP_CHECK_IF(nDtype != ge::DataType::DT_INT64,
        OP_LOGE(opName_, "input shape dtype should be int64 but got %s.",
        Ops::Base::ToString(nDtype).c_str()), return ge::GRAPH_FAILED);
    
    // 校验 seed 类型
    auto seedDesc = context_->GetRequiredInputDesc(IN_SEED_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, seedDesc);
    auto seedDtype = seedDesc->GetDataType();
    OP_CHECK_IF(STATELESS_RAND_PERM_SUPPORT_DTYPE.count(seedDtype) == 0,
        OP_LOGE(opName_, "out shape dtype should be int64, int32, int16, int8, double, float16, bfloat16 but got %s.",
        Ops::Base::ToString(nDtype).c_str()), return ge::GRAPH_FAILED);
    
    // 校验 offset 类型
    auto offsetDesc = context_->GetRequiredInputDesc(IN_OFFSET_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, offsetDesc);
    auto offsetDtype_ = offsetDesc->GetDataType();
    OP_CHECK_IF(offsetDtype_ != ge::DataType::DT_INT64,
        OP_LOGE(opName_, "input offset Dtype should be int64, but got %s.",
        Ops::Base::ToString(offsetDtype_).c_str()), return ge::GRAPH_FAILED);

    OP_LOGI(opName_, "StatelessRandPermTiling::GetInputInfo end.");
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus StatelessRandPermTiling::GetOutputInfo()
{
    OP_LOGI(opName_, "StatelessRandPermTiling::GetOutputInfo begin.");
    auto outDesc = context_->GetOutputDesc(OUTPUT_IDX_Y);
    OP_CHECK_NULL_WITH_CONTEXT(context_, outDesc);
    auto outDtype = outDesc->GetDataType();
    OP_CHECK_IF(STATELESS_RAND_PERM_SUPPORT_DTYPE.count(outDtype) == 0,
        OP_LOGE(opName_, "out shape dtype should be int64, int32, int16, int8, double, float, float16, bfloat16 but got %s.", // shape 
        Ops::Base::ToString(outDtype).c_str()), return ge::GRAPH_FAILED);

    auto outputShape = context_->GetOutputShape(OUTPUT_IDX_Y);
    OP_CHECK_NULL_WITH_CONTEXT(context_, outputShape);
    // auto outTensor = outputShape->GetStorageShape();
    // outputSize_ = outTensor.GetShapeSize();
    OP_LOGI(opName_, "StatelessRandPermTiling::GetOutputInfo end.");
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus StatelessRandPermTiling::GetAttrInfo()
{
    OP_LOGI(opName_, "StatelessRandPermTiling::GetAttrInfo begin.");
    auto attrs = context_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context_, attrs);
    const auto attrDtype = attrs->GetAttrPointer<int64_t>(ATTR_TYPE_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, attrDtype);
    ge::DataType yDtype = static_cast<ge::DataType>(*attrDtype);
    OP_CHECK_IF(yDtype != ge::DataType::DT_INT64,
        OP_LOGE(opName_, "attrDtype should be int64, but got %s.",
        Ops::Base::ToString(yDtype).c_str()), return ge::GRAPH_FAILED);

    OP_LOGI(opName_, "StatelessRandPermTiling::GetAttrInfo end.");
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPrepareForStatelessRandpermTiling(gert::TilingParseContext* context)
{
    OP_LOGD(context->GetNodeName(), "Tiling Prepare For StatelessRandperm start");
    auto compileInfo = context->GetCompiledInfo<StatelessRandPermCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->totalCoreNum = ascendcPlatform.GetCoreNumAiv();
    uint64_t ubSizePlatForm;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatForm);
    // compileInfo->ubSizePlatForm = static_cast<int64_t>(ubSizePlatForm);
    // OP_CHECK_IF(
    //     (compileInfo->ubSizePlatForm <= 0), OP_LOGE(context->GetNodeName(), "Failed to get ub size"),
    //     return ge::GRAPH_FAILED);
    // OP_LOGD(context->GetNodeName(), "ub_size_platform is %lu", compileInfo->ubSizePlatForm);
    // compileInfo->sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    // OP_CHECK_IF(
    //     (compileInfo->sysWorkspaceSize < 0),
    //     OP_LOGE(context->GetNodeName(), "sysWorkspaceSize should be greater than or equal to zero"),
    //     return ge::GRAPH_FAILED);
    uint64_t totalUbSize = 0;
    platformInfo->GetLocalMemSize(fe::LocalMemType::UB, totalUbSize);
    OP_LOGD(context->GetNodeName(), "total ub size is %lu", totalUbSize);
    OP_LOGD(context->GetNodeName(), "Tiling prepare for StatelessRandperm end");
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingStatelessRandPerm(gert::TilingContext* tilingContext)
{
    OP_LOGD(tilingContext, "Entering TilingStatelessRandPerm");
    // StatelessRandPermTiling tilingObj(tilingContext);
    // return tilingObj.DoOpTiling();
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(StatelessRandPerm)
    .Tiling(TilingStatelessRandPerm)
    .TilingParse<StatelessRandPermCompileInfo>(TilingPrepareForStatelessRandpermTiling)
    .TilingInputsDataDependency({0});
}