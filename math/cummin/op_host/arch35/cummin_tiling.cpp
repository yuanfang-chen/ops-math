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
 * \file cumsum.cc
 * \brief cumsum tiling
 */

#include "cummin_tiling.h"

using namespace ge;

namespace optiling {
static constexpr uint64_t INPUT_X = 0;
static constexpr uint64_t DIM = 0;
static constexpr uint64_t RESERVED_UB = 4 * 1024;

// 1、获取平台信息比如CoreNum、UB/L1/L0C资源大小
ge::graphStatus CumminTiling::GetPlatformInfo()
{
    OP_LOGD(context_, "CumminTiling GetPlatformInfo.");
    compileInfo_ = static_cast<const CumminCompileInfo*>(context_->GetCompileInfo());
    OP_CHECK_NULL_WITH_CONTEXT(context_, compileInfo);

    return ge::GRAPH_SUCCESS;
}

// 2、获取INPUT/OUTPUT/ATTR信息
ge::graphStatus CumminTiling::GetShapeAttrsInfo()
{
    OP_LOGD(context_, "CumminTiling GetShapeAttrsInfo.");
    // 获取输入shape和dtype
    const gert::StorageShape* xShape = context_->GetInputShape(INPUT_X);
    OP_CHECK_NULL_WITH_CONTEXT(context_, xShape);

    auto attrs = context_->GetAttrs();
    OP_CHECK_IF((attrs == nullptr), OP_LOGE(context_, "Get attrs Failed."), return ge::GRAPH_FAILED);

    const int64_t dim = attrs->GetAttrPointer<int64_t>(DIM);

    int64_t dimNum = xShape.GetDimNum();

    OP_CHECK_IF(
        (dim < -dimNum || dim >= dimNum),
        OP_LOGE(context_, " dim must be in [%d, %d], dim: [%d].", -dimNum, dimNum - 1, dim), return ge::GRAPH_FAILED)
    dim = (dim + dimNum) % dimNum;
    for (int64_t i = 0; i < dim; i++) {
        M *= xShape.GetDim(i);
    }
    R = xShape.GetDim(dim);
    for (int64_t i = dim + 1; i < dimNum; i++) {
        N *= xShape.GetDim(i);
    }

    ge::DataType xDataType = context_->GetInputDesc(X_INDEX)->GetDataType();
    dSize_ = ge::GetSizeByDataType(xDataType);
    aligndN = Ops::Base::CeilAlign(N * dSize_, 32);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CumminTiling::DoUBSliceForM(int64_t M, int64_t length)
{
    tilingData_.computeM = Ops::Base::FloorDiv(ubSize_ - aligndN, aligndN * R);
    tilingData_.splitM = Ops::Base::CeilDiv(M, tilingData_.computeM);
    tilingData_.ReservedM = M % tilingData_.computeM;
    tilingData_.computeLength = N;
    tilingData_.allocLength = aligndN;
    tilingData_.regComputeTimes = Ops::Base::CeilDiv(N, compileInfo_.vRegSize);
    tilingData_.regComputeTimes = Ops::Base::CeilDiv(N, compileInfo_.vRegSize);
}

ge::graphStatus CumminTiling::DoUBSliceForR(CumminSplitInfo info, int64_t length)
{
    info.computeR = Ops::Base::FloorDiv(ubSize_ - aligndN, aligndN);
    info.splitR = Ops::Base::CeilDiv(R, tilingData_.computeR);
    info.ReservedR = M % tilingData_.computeR;
    info.computeLength = N;
    info.allocLength = aligndN;
}

ge::graphStatus CumminTiling::DoUBSliceForN(CumminSplitInfo info, int64_t length)
{
    info.computeN = Ops::Base::FloorAlign(ubSize_ / 2, 32) / dSize_;
    info.splitN = Ops::Base::CeilDiv(N, tilingData_.computeN);
    info.ReservedR = N % tilingData_.computeN;
    info.computeLength = tilingData_.computeN;
    info.allocLength = tilingData_.computeN;
    info.regComputeTimes = Ops::Base::CeilDiv(computeN, compileInfo_.vRegSize);
    info.regReservedComputeTimes = Ops::Base::CeilDiv(ReservedR, compileInfo_.vRegSize);
}

ge::graphStatus CumminTiling::DoUBSlice(CumminSplitInfo info, int64_t length)
{
    int64_t ubLines = Ops::Base::FloorDiv(ubSize_, Ops::Base::CeilAlign(length * dSize_, 32));
    // 一次处理多行N
    if (ubLines >= 2) {
        info.isNLoad=1;
        DoUBSliceForR(info, length);
    } else {
        info.isNLoad=0;
        DoUBSliceForN(info, length);
    }
}

// 3、计算数据切分TilingData
ge::graphStatus CumminTiling::DoOpTiling()
{
    OP_LOGD(opName_, "CumminTiling DoOpTiling.");
    // ub内存需要分配给y及indices
    ubSize_ = (compileInfo_.ub_size - RESERVED_UB) / (1 + 8 / dSize_) / 32 * 32;
    tilingData_.MRows = R / coreNum;
    // RN
    if (Ops::Base::FloorDiv(ubSize_ - aligndN, aligndN * R) > 1) {
        DoUBSliceForM(tilingData_.MRows, N);
    else{
        DoUBSlice(tilingData_.ProcessInfo,N);
    }
    

    auto reservedR = R % compileInfo_.core_num;

    // 对于R，N轴进行切分
    if (reservedR > 0) {
        tilingData_.coreNum = aligndN * dSize_ < 256 ? reservedR : compileInfo_ >
        // 根据 cacheline 切分N，不足2个cacheline 不值得切分。
        auto reservedCore = tilingData_.coreNum  / reservedR;
        tilingData_.formerCore = N % reservedCore;
        tilingData_.tailCore = tilingData_.coreNum - tilingData_.formerCore;
        auto formerComputeLength = N / reservedCore + 1;
        auto taileComputeLength = N / reservedCore;
        DoUBSlice(tilingData_.formerCoreInfo, formerComputeLength);
        DoUBSlice(tilingData_.tailCoreInfo, tileComputeLength);
    }
    blockDim_ = tilingData_.MRows > 0 ? compileInfo_.core_num : tilingData_.coreNum * reservedR;
    return ge::GRAPH_SUCCESS;
}

// 4、计算高阶API的TilingData
ge::graphStatus CumminTiling::DoLibApiTiling()
{
    return ge::GRAPH_SUCCESS;
}

uint64_t CumminTiling::GetTilingKey() const
{
    return 0;
}

ge::graphStatus CumminTiling::GetWorkspaceSize()
{
    workspaceSize_ = 0;
    return ge::GRAPH_SUCCESS;
}

// 7、保存Tiling数据
ge::graphStatus CumminTiling::PostTiling()
{
    OP_LOGD(context_, "CumminTiling PostTiling.");

    // 设置workspace大小
    auto workspaces = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspaces);
    workspaces[0] = workspaceSize_;

    auto res = context_->SetBlockDim(static_cast<uint32_t>(blockDim_));
    OP_CHECK_IF((res != ge::GRAPH_SUCCESS), OP_LOGE(opName_, "SetBlockDim failed."), return ge::GRAPH_FAILED);

    res = context_->SetLocalMemorySize(ubSize_);
    OP_CHECK_IF((res != ge::GRAPH_SUCCESS), OP_LOGE(opName_, "SetLocalMemorySize failed."), return ge::GRAPH_FAILED);

    errno_t ret = memcpy_s(
        context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity(), &tilingData_,
        sizeof(CumminRegbaseTilingData));
    if (ret != EOK) {
        OP_LOGE(context_->GetNodeName(), "memcpy_s failed, ret=%d", ret);
        return ge::GRAPH_FAILED;
    }
    context_->GetRawTilingData()->SetDataSize(sizeof(CumminRegbaseTilingData));

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus Tiling4Cummin(gert::TilingContext* context)
{
    OP_LOGD(context, "Tiling4Cummin start.");

    CumminTiling cumminTiling(context) auto ret = cumminTiling.DoTiling();
    OP_CHECK_IF((ret == ge::GRAPH_FAILED), OP_LOGD(context, "Tiling4Cummin  failed!"), return ge::GRAPH_FAILED);

    OP_LOGD(context, "Tiling4Cummin end.");
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPrepare4CumminAscendc(gert::TilingParseContext* context)
{
    OP_LOGD(context->GetNodeName(), "Enter TilingPrepare4CumminAscendc.");

    auto compileInfo = context->GetCompiledInfo<CumminCompileInfo>();

    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);

    compileInfo->core_num = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(
        (compileInfo->core_num <= 0), OP_LOGE(context->GetNodeName(), "core num is negative."),
        return ge::GRAPH_FAILED);

    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    compileInfo->ub_size = static_cast<int64_t>(ubSize);
    OP_CHECK_IF(
        (compileInfo->ub_size <= 0), OP_LOGE(context->GetNodeName(), "fail to get ub size."), return ge::GRAPH_FAILED);

    compileInfo->clSize = Ops::Base::GetCacheLineSize(context);
    OP_CHECK_IF(
        (compileInfo->clSize <= 0), OP_LOGE(context->GetNodeName(), "fail to get cache line size."),
        return ge::GRAPH_FAILED);

    compileInfo->blockSize = Ops::Base::GetUbBlockSize(context);
    OP_CHECK_IF(
        (compileInfo->blockSize <= 0), OP_LOGE(context->GetNodeName(), "fail to get block size."),
        return ge::GRAPH_FAILED);

    compileInfo->vRegSize = Ops::Base::GetVRegSize(context);
    OP_CHECK_IF(
        (compileInfo->vRegSize <= 0), OP_LOGE(context->GetNodeName(), "fail to get vReg size."),
        return ge::GRAPH_FAILED);

    OP_LOGD(context->GetNodeName(), "Exit TilingPrepare4CumminAscendc.");
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPrepare4Cummin(gert::TilingParseContext* context)
{
    auto compile_info = context->GetCompiledInfo<CumminCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compile_info);
    OP_LOGD("TilingPrepare4Cummin", "Ascend C TilingPrepare4Cummin success.");
    return TilingPrepare4CumminAscendc(context);
}

// register tiling interface of the Cummin op.
IMPL_OP_OPTILING(Cummin).Tiling(Tiling4Cummin).TilingParse<CumminCompileInfo>(TilingPrepare4Cummin);
} // namespace optiling
