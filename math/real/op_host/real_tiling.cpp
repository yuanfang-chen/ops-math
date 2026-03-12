/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file real_tiling.cpp
 * \brief real tiling cpp
 */

#include <cmath>
#include <type_traits>
#include "real_tiling.h"
#include "register/op_impl_registry.h"
#include "log/log.h"
#include "util/math_util.h"
#include "util/fp16.h"

namespace optiling {
using namespace Ops::Math::OpTiling;

constexpr static int32_t INDEX_INPUT_X = 0;
constexpr static int32_t INDEX_OUTPUT_Y = 0;
constexpr static size_t WORKSPACE_COUNT = 1;

static inline int64_t Align128CeilSize(int64_t value)
{
    return static_cast<int64_t>((value + CORE_MINEST_NUM - 1) / CORE_MINEST_NUM * CORE_MINEST_NUM);
}

static inline int64_t Align128FloorSize(int64_t value)
{
    return static_cast<int64_t>((value / CORE_MINEST_NUM) * CORE_MINEST_NUM);
}

static inline int64_t Div(int64_t a, int64_t b)
{
    if (b > 0) {
        return a / b;
    }
    return a;
}

static ge::graphStatus CheckDtypeIsValid(
    gert::TilingContext* context, ge::DataType input, ge::DataType output)
{
    std::set<ge::DataType> inputDtype = {ge::DT_COMPLEX32, ge::DT_COMPLEX64, ge::DT_FLOAT16, ge::DT_FLOAT};
    std::set<ge::DataType> outputDtype = {ge::DT_FLOAT16, ge::DT_FLOAT};

    OP_CHECK_IF(
        inputDtype.count(input) == 0,
        OP_LOGE(
            context->GetNodeName(),
            "Input dtype(%s) is invalid, it should be complex32, complex64, float16 or float.",
            Ops::Base::ToString(input).c_str()),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        outputDtype.count(output) == 0,
        OP_LOGE(
            context->GetNodeName(),
            "Output dtype(%s) is invalid, it should be float16 or float.",
            Ops::Base::ToString(output).c_str()),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CalcRealTilingParam(
    const gert::TilingContext* context, RealTilingParam& tilingParam, ge::DataType inputDtype, ge::DataType outputDtype)
{
    OP_LOGD(context->GetNodeName(), "TilingReal Enter CalcRealTilingParam function.");

    // 分核
    int64_t numOfPerCore = tilingParam.totalLength;
    int64_t usedCoreNum = 1;
    if (tilingParam.totalLength > CORE_MINEST_NUM) {
        numOfPerCore =
            Align128CeilSize((tilingParam.totalLength + tilingParam.totalCoreNum - 1) / tilingParam.totalCoreNum);
        if (numOfPerCore <= 0) {
            OP_LOGE(context->GetNodeName(), "numOfPerCore should be positive, got %ld.", numOfPerCore);
            return ge::GRAPH_FAILED;
        }
        usedCoreNum =
            std::min(Div((tilingParam.totalLength + numOfPerCore - 1), numOfPerCore), tilingParam.totalCoreNum);
    }
    int64_t numOfTailCore = tilingParam.totalLength - (usedCoreNum - 1) * numOfPerCore;

    // UB切分 - 根据输入类型优化UB利用率
    // Complex类型 (COMPLEX32/64 -> FLOAT16/FLOAT):
    //   - 输入buffer: 2x空间 (复数实部+虚部)，单缓冲(BUFFER_NUM=1)
    //     计算后立即释放输入buffer，无需双缓冲
    //   - 输出buffer: 1x空间 (实数)，双缓冲(BUFFER_NUM=2)用于流水线写回
    //   - 总系数: 2*1 + 1*2 = 4，比原来的6节省33% UB空间
    // Real类型 (FLOAT16/FLOAT -> FLOAT16/FLOAT):
    //   - 输入buffer: 1x空间
    //   - 输出buffer: 1x空间 (复用输入buffer via TQueBind)
    //   - 仅使用1个buffer: 1 * 2 = 2倍系数
    bool isComplexInput = (inputDtype == ge::DT_COMPLEX32 || inputDtype == ge::DT_COMPLEX64);
    int32_t outputSize = ge::GetSizeByDataType(outputDtype);

    // UB倍数: complex=4 (优化后), real=2
    int64_t ubMultiplier = isComplexInput ? 4 : 2;

    int64_t ubAvailable = (tilingParam.totalUbSize - RESERVED_UB_SIZE);
    if (ubAvailable <= 0) {
        OP_LOGE(context->GetNodeName(), "Insufficient UB size after reserved space.");
        return ge::GRAPH_FAILED;
    }

    // 直接计算每循环可处理元素数，避免二次除法
    int64_t ubOneLoopNum = Align128FloorSize(ubAvailable / (outputSize * ubMultiplier));

    OP_LOGD(context->GetNodeName(),
        "UB Calculation: totalUbSize=%ld, ubAvailable=%ld, ubMultiplier=%ld (complex=%d), ubOneLoopNum=%ld",
        tilingParam.totalUbSize, ubAvailable, ubMultiplier, isComplexInput, ubOneLoopNum);

    // kernel 切分参数
    int64_t perOfPerCore = (numOfPerCore < ubOneLoopNum) ? numOfPerCore : ubOneLoopNum;
    int64_t loopOfPerCore = Ops::Base::CeilDiv(numOfPerCore, perOfPerCore);
    int64_t tailOfPerCore = numOfPerCore - perOfPerCore * (loopOfPerCore - 1);
    int64_t perOfTailCore = (numOfTailCore < ubOneLoopNum) ? numOfTailCore : ubOneLoopNum;
    int64_t loopOfTailCore = Ops::Base::CeilDiv(numOfTailCore, perOfTailCore);
    int64_t tailOfTailCore = numOfTailCore - perOfTailCore * (loopOfTailCore - 1);

    // 赋值给tilingParam
    tilingParam.usedCoreNum = usedCoreNum;
    tilingParam.ubOneLoopNum = ubOneLoopNum;
    tilingParam.numOfPerCore = numOfPerCore;
    tilingParam.loopOfPerCore = loopOfPerCore;
    tilingParam.perOfPerCore = perOfPerCore;
    tilingParam.tailOfPerCore = tailOfPerCore;
    tilingParam.numOfTailCore = numOfTailCore;
    tilingParam.loopOfTailCore = loopOfTailCore;
    tilingParam.perOfTailCore = perOfTailCore;
    tilingParam.tailOfTailCore = tailOfTailCore;

    OP_LOGD(context->GetNodeName(),
        "CalcRealTilingParam: totalLength=%ld, totalCoreNum=%ld, totalUbSize=%ld, usedCoreNum=%ld, ubOneLoopNum=%ld, "
        "numOfPerCore=%ld, loopOfPerCore=%ld, perOfPerCore=%ld, tailOfPerCore=%ld, numOfTailCore=%ld, "
        "loopOfTailCore=%ld, perOfTailCore=%ld, tailOfTailCore=%ld",
        tilingParam.totalLength, tilingParam.totalCoreNum, tilingParam.totalUbSize, tilingParam.usedCoreNum,
        tilingParam.ubOneLoopNum, tilingParam.numOfPerCore, tilingParam.loopOfPerCore, tilingParam.perOfPerCore,
        tilingParam.tailOfPerCore, tilingParam.numOfTailCore, tilingParam.loopOfTailCore, tilingParam.perOfTailCore,
        tilingParam.tailOfTailCore);

    return ge::GRAPH_SUCCESS;
}

class RealMemBaseTilingClass : public TilingBaseClass
{
public:
    explicit RealMemBaseTilingClass(gert::TilingContext* context) : TilingBaseClass(context)
    {}

    void Reset(gert::TilingContext* context) override
    {
        TilingBaseClass::Reset(context);
    }

protected:
    ge::graphStatus GetPlatformInfo() override
    {
        auto platformInfo = context_->GetPlatformInfo();
        if (platformInfo != nullptr) {
            auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
            npuArch_ = ascendcPlatform.GetCurNpuArch();
            tilingParam_.totalCoreNum = ascendcPlatform.GetCoreNumAiv();

            uint64_t ubSizePlatForm = 0;
            ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatForm);
            tilingParam_.totalUbSize = static_cast<int64_t>(ubSizePlatForm);
        } else {
            auto compileInfoPtr = reinterpret_cast<const RealCompileInfo*>(context_->GetCompileInfo());
            OP_CHECK_IF(compileInfoPtr == nullptr, OP_LOGE(context_, "compile info is null"), return ge::GRAPH_FAILED);
            npuArch_ = compileInfoPtr->npuArch;
            tilingParam_.totalCoreNum = compileInfoPtr->totalCoreNum;
            tilingParam_.totalUbSize = static_cast<int64_t>(compileInfoPtr->ubSizePlatForm);
        }

        return ge::GRAPH_SUCCESS;
    }

    ge::graphStatus GetWorkspaceSize() override
    {
        return ge::GRAPH_SUCCESS;
    }

    ge::graphStatus DoLibApiTiling() override
    {
        return ge::GRAPH_SUCCESS;
    }

    bool IsCapable() override
    {
        return (!Ops::Math::OpTiling::IsRegbaseSocVersion(context_));
    }

    ge::graphStatus DoOpTiling() override;

    ge::graphStatus PostTiling() override;

    ge::graphStatus GetShapeAttrsInfo() override
    {
        return ge::GRAPH_SUCCESS;
    }

    uint64_t GetTilingKey() const override
    {
        return context_->GetTilingKey();
    }

    NpuArch npuArch_;
    RealTilingData tilingData_;
    RealTilingParam tilingParam_;
};

static ge::graphStatus SetTilingTilingKeyForReal(
    gert::TilingContext* context, int64_t& tilingKey, const ge::DataType inputDtype)
{
    // Set tilingKey based on input dtype to distinguish between complex extraction and identity
    switch (inputDtype) {
        case ge::DT_COMPLEX32:
            tilingKey = static_cast<int64_t>(RealTilingKey::TILINGKEY_COMPLEX32);
            break;
        case ge::DT_COMPLEX64:
            tilingKey = static_cast<int64_t>(RealTilingKey::TILINGKEY_COMPLEX64);
            break;
        case ge::DT_FLOAT16:
            tilingKey = static_cast<int64_t>(RealTilingKey::TILINGKEY_FLOAT16);
            break;
        case ge::DT_FLOAT:
            tilingKey = static_cast<int64_t>(RealTilingKey::TILINGKEY_FLOAT);
            break;
        default:
            OP_LOGE(context->GetNodeName(), "set tilingKey fail: unsupported input dtype %d", static_cast<int>(inputDtype));
            return ge::GRAPH_FAILED;
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus RealMemBaseTilingClass::DoOpTiling()
{
    OP_LOGD(context_->GetNodeName(), "Tiling4Real enter.");

    auto xShape = context_->GetInputShape(INDEX_INPUT_X);
    OP_CHECK_NULL_WITH_CONTEXT(context_, xShape);

    int64_t totalLength = xShape->GetStorageShape().GetShapeSize();
    OP_CHECK_IF((totalLength == 0), OP_LOGE(context_->GetNodeName(), "Real input shape size is 0"),
        return ge::GRAPH_FAILED);

    auto inputDesc = context_->GetInputDesc(INDEX_INPUT_X);
    OP_CHECK_NULL_WITH_CONTEXT(context_, inputDesc);
    ge::DataType inputDtype = inputDesc->GetDataType();
    ge::DataType outputDtype = context_->GetOutputDesc(INDEX_OUTPUT_Y)->GetDataType();

    auto ret = CheckDtypeIsValid(context_, inputDtype, outputDtype);
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }

    tilingParam_.totalLength = totalLength;

    // Calculate tiling parameters
    OP_CHECK_IF(
        CalcRealTilingParam(context_, tilingParam_, inputDtype, outputDtype) != ge::GRAPH_SUCCESS,
        OP_LOGE(context_->GetNodeName(), "CalcRealTilingParam fail."), return ge::GRAPH_FAILED);

    // Set tiling key
    int64_t tilingKey = 0;
    OP_CHECK_IF(
        SetTilingTilingKeyForReal(context_, tilingKey, inputDtype) != ge::GRAPH_SUCCESS,
        OP_LOGE(context_->GetNodeName(), "set TilingKey fail."), return ge::GRAPH_FAILED);
    tilingParam_.tilingKey = tilingKey;

    OP_LOGD(context_->GetNodeName(), "Tiling4Real exit.");
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus RealMemBaseTilingClass::PostTiling()
{
    tilingData_.set_totalCoreNum(tilingParam_.totalCoreNum);
    tilingData_.set_totalUbSize(tilingParam_.totalUbSize);
    tilingData_.set_totalLength(tilingParam_.totalLength);
    tilingData_.set_usedCoreNum(tilingParam_.usedCoreNum);
    tilingData_.set_ubOneLoopNum(tilingParam_.ubOneLoopNum);
    tilingData_.set_numOfPerCore(tilingParam_.numOfPerCore);
    tilingData_.set_loopOfPerCore(tilingParam_.loopOfPerCore);
    tilingData_.set_perOfPerCore(tilingParam_.perOfPerCore);
    tilingData_.set_tailOfPerCore(tilingParam_.tailOfPerCore);
    tilingData_.set_numOfTailCore(tilingParam_.numOfTailCore);
    tilingData_.set_loopOfTailCore(tilingParam_.loopOfTailCore);
    tilingData_.set_perOfTailCore(tilingParam_.perOfTailCore);
    tilingData_.set_tailOfTailCore(tilingParam_.tailOfTailCore);
    tilingData_.set_tilingKey(tilingParam_.tilingKey);

    // 设置 userWorkspace
    size_t* userWorkspaceSize = context_->GetWorkspaceSizes(WORKSPACE_COUNT);
    OP_CHECK_NULL_WITH_CONTEXT(context_, userWorkspaceSize);
    userWorkspaceSize[0] = RESERVED_WORKSPACE;

    auto rawTilingDataPtr = context_->GetRawTilingData();
    OP_CHECK_NULL_WITH_CONTEXT(context_, rawTilingDataPtr);
    if (tilingData_.GetDataSize() > rawTilingDataPtr->GetCapacity()) {
        return ge::GRAPH_FAILED;
    }
    tilingData_.SaveToBuffer(rawTilingDataPtr->GetData(), rawTilingDataPtr->GetCapacity());
    rawTilingDataPtr->SetDataSize(tilingData_.GetDataSize());

    context_->SetBlockDim(tilingData_.get_usedCoreNum());
    context_->SetTilingKey(tilingData_.get_tilingKey());

    OP_LOGD(
        context_->GetNodeName(),
        "tilingData: totalLength=%ld, totalCoreNum=%ld, totalUbSize=%ld, usedCoreNum=%ld, ubOneLoopNum=%ld, "
        "numOfPerCore=%ld, loopOfPerCore=%ld, perOfPerCore=%ld, tailOfPerCore=%ld, "
        "numOfTailCore=%ld, loopOfTailCore=%ld, perOfTailCore=%ld, tailOfTailCore=%ld, tilingKey=%ld",
        tilingData_.get_totalLength(), tilingData_.get_totalCoreNum(), tilingData_.get_totalUbSize(),
        tilingData_.get_usedCoreNum(), tilingData_.get_ubOneLoopNum(),
        tilingData_.get_numOfPerCore(), tilingData_.get_loopOfPerCore(), tilingData_.get_perOfPerCore(),
        tilingData_.get_tailOfPerCore(), tilingData_.get_numOfTailCore(), tilingData_.get_loopOfTailCore(),
        tilingData_.get_perOfTailCore(), tilingData_.get_tailOfTailCore(), tilingData_.get_tilingKey());

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus Tiling4Real(gert::TilingContext* context)
{
    return TilingRegistry::GetInstance().DoTilingImpl(context);
}

static ge::graphStatus TilingPrepare4Real(gert::TilingParseContext* context)
{
    OP_LOGD(context->GetNodeName(), "TilingPrepare4Real enter.");

    auto compileInfo = context->GetCompiledInfo<RealCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->totalCoreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(
        (compileInfo->totalCoreNum <= 0),
        OP_LOGE(context->GetNodeName(), "TilingPrepare4Real fail to get core num."), return ge::GRAPH_FAILED);

    uint64_t ubSizePlatForm;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatForm);
    compileInfo->ubSizePlatForm = static_cast<int64_t>(ubSizePlatForm);
    OP_CHECK_IF(
        (compileInfo->ubSizePlatForm <= 0),
        OP_LOGE(context->GetNodeName(), "TilingPrepare4Real fail to get ub size."), return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

REGISTER_OPS_TILING_TEMPLATE(Real, RealMemBaseTilingClass, 1000);

IMPL_OP_OPTILING(Real)
    .Tiling(Tiling4Real)
    .TilingParse<RealCompileInfo>(TilingPrepare4Real);
} // namespace optiling
