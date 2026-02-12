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
    tilingData_.R = R;
    tilingData_.N = N;
    ge::DataType xDataType = context_->GetInputDesc(X_INDEX)->GetDataType();
    dSize_ = ge::GetSizeByDataType(xDataType);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CumminTiling::DoUBSlice(CumminNData& data, int64_t M, int64_t length)
{
    
    // UB中存在多少行，最少每次处理两行
    data.ubLines = std::max(Ops::Base::FloorDiv(ubSize_, Ops::Base::CeilAlign(length * dSize_, 32)), 2);
    auto ubSizePerLine = Ops::Base::FloorAlign((ubSize_ / data.ubLines), 32);
    data.splitN = Ops::Base::CeilDiv(length * dSize_, ubSizeperLine);
    // 分行处理剩余长度
    data.reservedLength = data.splitNums > 1 : (N * dSize_ % ubSizePerLine) / dSize_ : 0;

    data.computeLength = data.splitNums > 1 ? ubSizePerLine / dSize_ : N;
    data.allocLength = Ops::base::CeilAlign(data.computeLength, 32 / dSize_);
    // RegTensor 计算次数。
    data.regComputeTimes = data.computeLength * dSize_ / compileInfo_.vRegSize;
    data.regReservedComputeTimes = data.reservedLength * dSize_ / compileInfo_.vRegSize;
    data.splitR = Ops::Base::CeilDiv(R - 1, ubLines - 1);
}

// 3、计算数据切分TilingData
ge::graphStatus CumminTiling::DoOpTiling()
{
    OP_LOGD(opName_, "CumminTiling DoOpTiling.");
    ubSize_ = (compileInfo_.ub_size - RESERVED_UB);
    tilingData_.MRows = R / compileInfo_.core_num / (1 + 8 / dSize_);

    if(data.splitR = Ops::Base::FloorDiv(ubSize_, Ops::Base::CeilAlign(N * dSize_, 32) * R);) {
        
    }

    DoUBSlice(tilingData_.data, tilingData_.MRows, N);

    auto reservedR = R % compileInfo_.core_num;

    // 对于R，N轴进行切分
    if (reservedR > 0) {
        // 根据 cacheline 切分N，不足2个cacheline 不值得切分。、
        auto rows = N * dSize_ / 512;
        auto reservedCore = compileInfo_.core_num / reservedR;
        tilingData_.formerCore = rows % reservedCore;
        auto formerComputeLength = (rows / reservedCore + 1) * 512;
        auto tileComputeLength = (rows / reservedCore) * 512;
        tilingData_.tailCore = tilingData_.tileComputeLength > 0 ? reservedCore - formerCore : 0;
        tilingData_.coreNum = tilingData_.formerCore + tilingData_.tailCore;
        // 尾轴需要帮忙处理一下剩余的数据
        auto tileReserLength = N * dSize_ % 512 / dSize_;
        DoUBSlice(tilingData_.data, formerComputeLength);
        if (tilingData_.tailCore > 0) {
            DoUBSlice(tilingData_.tailData, 1, tileComputeLength);
            DoUBSlice(tilingData_.lastData, 1, tileComputeLength + tileReserLength);
        } else {
            DoUBSlice(tilingData_.lastData, 1, formerComputeLength + tileReserLength);
        }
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
