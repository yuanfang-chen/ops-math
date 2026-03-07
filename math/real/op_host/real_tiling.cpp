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
 * \brief Real operator tiling implementation for Ascend910B
 */

#include <sstream>
#include "register/op_impl_registry.h"
#include "platform/platform_ascendc.h"
#include "platform/platform_infos_def.h"
#include "log/log.h"
#include "real_tiling.h"

namespace optiling {

constexpr uint64_t COMPLEX32_MODE = 1UL;
constexpr uint64_t COMPLEX64_MODE = 2UL;
constexpr uint64_t COMPLEX128_MODE = 3UL;
constexpr uint64_t FLOAT16_MODE = 4UL;
constexpr uint64_t FLOAT_MODE = 5UL;
constexpr uint64_t DOUBLE_MODE = 6UL;

constexpr int64_t SIZE_OF_B16 = 2;
constexpr int64_t SIZE_OF_B32 = 4;
constexpr int64_t SIZE_OF_B64 = 8;
constexpr int64_t BYTE_BLOCK = 32;

class RealTiling
{
public:
    explicit RealTiling(gert::TilingContext* context) : tilingContext(context) {};
    ge::graphStatus Init();
    ge::graphStatus RunKernelTiling();

private:
    void SetTilingKeyMode(ge::DataType dType);
    int64_t GetNeedCoreNum(const int64_t coreNumPlatform, ge::DataType dType);
    void GetUsedBytesPerDataInKernel(ge::DataType dType);
    void CalTiling(ge::DataType dType);

    RealTilingData tilingData;
    gert::TilingContext* tilingContext = nullptr;
    int64_t coreNum = 0;
    int64_t totalLength = 1;
    int64_t tileLength = 0;
    int64_t formerNum = 0;
    int64_t tailNum = 0;
    int64_t formerLength = 0;
    int64_t tailLength = 0;
    uint64_t ubSizePlatForm = 0UL;
    int64_t bytesPerData = 0;
    platform_ascendc::SocVersion socVersion = platform_ascendc::SocVersion::ASCEND910B;
};

void RealTiling::GetUsedBytesPerDataInKernel(ge::DataType dType)
{
    // Calculate the bytes needed for one data element
    // For double buffer: input + output
    switch (dType) {
        case ge::DT_COMPLEX32:
            bytesPerData = SIZE_OF_B32 * 2; // complex32 = 2 * float16
            break;
        case ge::DT_COMPLEX64:
            bytesPerData = SIZE_OF_B64 * 2; // complex64 = 2 * float32
            break;
        case ge::DT_COMPLEX128:
            bytesPerData = SIZE_OF_B64 * 4; // complex128 = 2 * float64
            break;
        case ge::DT_FLOAT16:
            bytesPerData = SIZE_OF_B16 * 2; // input + output
            break;
        case ge::DT_FLOAT:
            bytesPerData = SIZE_OF_B32 * 2; // input + output
            break;
        case ge::DT_DOUBLE:
            bytesPerData = SIZE_OF_B64 * 2; // input + output
            break;
        default:
            bytesPerData = SIZE_OF_B32 * 2;
            break;
    }
}

int64_t RealTiling::GetNeedCoreNum(const int64_t coreNumPlatform, ge::DataType dType)
{
    int64_t needCoreNum = 0;
    if (totalLength <= coreNumPlatform) {
        needCoreNum = totalLength;
    } else {
        needCoreNum = coreNumPlatform;
    }
    return needCoreNum;
}

void RealTiling::CalTiling(ge::DataType dType)
{
    int64_t ubSizeCanUse = ubSizePlatForm * 0.6; // Use 60% of UB space
    int64_t tileNum = ubSizeCanUse / bytesPerData;

    tileLength = totalLength / coreNum;
    if (tileLength > tileNum) {
        tileLength = tileNum;
    }
    if (tileLength <= 0) {
        tileLength = 1;
    }

    formerNum = totalLength / tileLength;
    if (formerNum > coreNum) {
        formerNum = coreNum;
    }
    tailNum = coreNum - formerNum;

    formerLength = tileLength;
    tailLength = totalLength - formerNum * tileLength;
}

void RealTiling::SetTilingKeyMode(ge::DataType dType)
{
    uint64_t mode = 0;
    switch (dType) {
        case ge::DT_COMPLEX32:
            mode = COMPLEX32_MODE;
            break;
        case ge::DT_COMPLEX64:
            mode = COMPLEX64_MODE;
            break;
        case ge::DT_COMPLEX128:
            mode = COMPLEX128_MODE;
            break;
        case ge::DT_FLOAT16:
            mode = FLOAT16_MODE;
            break;
        case ge::DT_FLOAT:
            mode = FLOAT_MODE;
            break;
        case ge::DT_DOUBLE:
            mode = DOUBLE_MODE;
            break;
        default:
            mode = FLOAT_MODE;
            break;
    }
    tilingContext->SetTilingKey(mode);
}

ge::graphStatus RealTiling::Init()
{
    // Get input shape
    const gert::Shape* xShape = tilingContext->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(xShape, return ge::GRAPH_FAILED);

    totalLength = xShape->GetStorageShape().GetShapeSize();
    if (totalLength == 0) {
        OP_LOGE(tilingContext, "Real input shape size is 0");
        return ge::GRAPH_FAILED;
    }

    // Get input dtype
    auto inputDesc = tilingContext->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(inputDesc, return ge::GRAPH_FAILED);
    ge::DataType dType = inputDesc->GetDataType();

    // Get platform info
    auto compileInfoPtr = tilingContext->GetCompiledInfo<RealCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(compileInfoPtr, return ge::GRAPH_FAILED);

    ubSizePlatForm = compileInfoPtr->ubSizePlatForm;
    coreNum = compileInfoPtr->totalCoreNum;

    GetUsedBytesPerDataInKernel(dType);
    coreNum = GetNeedCoreNum(coreNum, dType);
    CalTiling(dType);
    SetTilingKeyMode(dType);

    // Set tiling data
    tilingData.set_totalLength(totalLength);
    tilingData.set_tileLength(tileLength);
    tilingData.set_formerNum(formerNum);
    tilingData.set_tailNum(tailNum);
    tilingData.set_formerLength(formerLength);
    tilingData.set_tailLength(tailLength);

    tilingContext->SetBlockDim(coreNum);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus RealTiling::RunKernelTiling()
{
    auto tilingDataPtr = tilingContext->GetRawTilingData();
    OP_CHECK_NULL_WITH_CONTEXT(tilingDataPtr, return ge::GRAPH_FAILED);

    auto* runtimeTilingData = reinterpret_cast<RealTilingData*>(tilingDataPtr);
    *runtimeTilingData = tilingData;

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingForReal(gert::TilingContext* context)
{
    OP_LOGD("RealTiling", "Enter TilingForReal");
    OP_CHECK_NULL_WITH_CONTEXT(context, return ge::GRAPH_FAILED);

    RealTiling realTiling(context);
    ge::graphStatus ret = realTiling.Init();
    OP_CHECK_IF(ret != ge::GRAPH_FAILED, return ret, return ge::GRAPH_FAILED);

    return realTiling.RunKernelTiling();
}

ge::graphStatus TilingPrepareForReal(gert::TilingParseContext* context)
{
    auto compileInfoPtr = context->GetCompiledInfo<RealCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfoPtr);
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    compileInfoPtr->totalCoreNum = ascendcPlatform.GetCoreNumAiv();
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfoPtr->ubSizePlatForm);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(Real).Tiling(TilingForReal)
    .TilingParse<RealCompileInfo>(TilingPrepareForReal);

} // namespace optiling
