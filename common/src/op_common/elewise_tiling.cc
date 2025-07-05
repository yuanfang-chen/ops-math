/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2024-2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file elewise_tiling.cc
 * \brief
 */
#include "elewise_tiling.h"
#include "op_log.h"
#include "error_log.h"
#include "auto_tiling_rt2.h"
#include "shape_utils.h"

using namespace optiling;
using namespace ge;

namespace optiling {
static constexpr int64_t REPEAT_BYTES = 256;
static constexpr uint64_t COMPUTE_KEY_OFFSET = 1000000;
static constexpr uint64_t COMPUTE_KEY = 0;
static constexpr uint64_t SCHEDULE_KEY = 100;
static constexpr int64_t MIN_TILING_BITS_SIZE_PER_CORE = 32768; // 4KB

uint64_t GetComputeKey()
{
    return COMPUTE_KEY;
}

uint64_t GetScheduleKey()
{
    return SCHEDULE_KEY;
}

int64_t GetMaxElemNum(int64_t ubSize, const ComputeParams& computeParams) 
{
    int64_t minDtypeBits = computeParams.minDtypeBits;
    int64_t extraSize = computeParams.extraSize[0];
    int64_t bufferDivisor = computeParams.bufferDivisor[0];
    int64_t maxElemNums = (ubSize - extraSize) * BITS_NUM / bufferDivisor;
    int64_t alignFactor = REPEAT_BYTES * BITS_NUM / minDtypeBits;
    int64_t maxElemNumAlign = maxElemNums / alignFactor * alignFactor;
    return maxElemNumAlign;
}

ge::graphStatus ElewiseTiling(const ElewiseTilingParams& elewiseTilingParams, ElewiseTilingData& elewiseTilingData)
{
    int64_t dim0 = 1;
    for (uint64_t i = 0; i < elewiseTilingParams.shape.GetDimNum(); i++) {
        OP_TILING_CHECK(elewiseTilingParams.shape.GetDim(i) == 0,
                        VECTOR_INNER_ERR_REPORT_TILIING("ElewiseTiling", "elewiseTiling dim can not be 0"),
                        return ge::GRAPH_FAILED);
        dim0 = dim0 * elewiseTilingParams.shape.GetDim(i);
    }

    uint64_t computeKey = GetComputeKey();

    auto iter = elewiseTilingParams.computeMap.find(computeKey);
    ComputeParams computeParams;
    if (iter != elewiseTilingParams.computeMap.end()) {
        computeParams = iter->second;
    } else {
        VECTOR_INNER_ERR_REPORT_TILIING("ElewiseTiling", "can not find computeKey");
        return ge::GRAPH_FAILED;
    }

    OP_TILING_CHECK(elewiseTilingParams.coreNum == 0,
                    VECTOR_INNER_ERR_REPORT_TILIING("ElewiseTiling", "coreNum can not be 0"), return ge::GRAPH_FAILED);

    OP_TILING_CHECK(elewiseTilingParams.ubSize < computeParams.extraSize[0],
                    VECTOR_INNER_ERR_REPORT_TILIING("ElewiseTiling", "ubSize is smaller than extra size"), return ge::GRAPH_FAILED);

    int64_t coreNum = (dim0 * computeParams.minDtypeBits + MIN_TILING_BITS_SIZE_PER_CORE - 1) /
                      MIN_TILING_BITS_SIZE_PER_CORE;
    if (coreNum > elewiseTilingParams.coreNum) {
        coreNum = elewiseTilingParams.coreNum;
    }
    int64_t blockFormer = ((dim0 + coreNum - 1) / coreNum + 7) / 8 * 8;
    int64_t blockNum = (dim0 + blockFormer - 1) / blockFormer;
    int64_t blockTail = dim0 - (blockNum - 1) * blockFormer;

    int64_t maxElemNum = GetMaxElemNum(elewiseTilingParams.ubSize, computeParams);
    int64_t ubFormer = maxElemNum;
    OP_TILING_CHECK(ubFormer == 0, VECTOR_INNER_ERR_REPORT_TILIING("ElewiseTiling", "ubFormer can not be 0"),
                    return ge::GRAPH_FAILED);
    int64_t ubLoopOfFormerBlock = (blockFormer + ubFormer - 1) / ubFormer;
    int64_t ubLoopOfTailBlock = (blockTail + ubFormer - 1) / ubFormer;
    int64_t ubTailOfFormerBlock = blockFormer - (ubLoopOfFormerBlock - 1) * ubFormer;
    int64_t ubTailOfTailBlock = blockTail - (ubLoopOfTailBlock - 1) * ubFormer;

    uint64_t scheduleKey = GetScheduleKey();

    elewiseTilingData.innerKey = computeKey * COMPUTE_KEY_OFFSET + scheduleKey;
    elewiseTilingData.dim0 = dim0;
    elewiseTilingData.blockFormer = blockFormer;
    elewiseTilingData.blockNum = blockNum;
    elewiseTilingData.ubFormer = ubFormer;
    elewiseTilingData.ubLoopOfFormerBlock = ubLoopOfFormerBlock;
    elewiseTilingData.ubLoopOfTailBlock = ubLoopOfTailBlock;
    elewiseTilingData.ubTailOfFormerBlock = ubTailOfFormerBlock;
    elewiseTilingData.ubTailOfTailBlock = ubTailOfTailBlock;
    elewiseTilingData.elemNum = maxElemNum;
    return ge::GRAPH_SUCCESS;
}

bool IsSameElewiseShape(const gert::Shape& shape1, const gert::Shape& shape2)
{
    if (shape1.IsScalar() || shape2.IsScalar() || 
        shape1.GetShapeSize() == 1 || shape2.GetShapeSize() == 1) {
        return true;
    }
    
    if (shape1.GetDimNum() != shape2.GetDimNum()) {
        VECTOR_INNER_ERR_REPORT_TILIING("ElewiseTiling",
                                        "elewise shape dim num is not equal, shape1 is %zu, shape2 is %zu",
                                        shape1.GetDimNum(), shape2.GetDimNum());
        return false;
    }

    for (size_t i = 0; i < shape1.GetDimNum(); i++) {
        if (shape1.GetDim(i) != shape2.GetDim(i)) {
            VECTOR_INNER_ERR_REPORT_TILIING("ElewiseTiling",
                                            "elewise shape dim %zu not equal, shape1 is %ld, shape2 is %ld",
                                            i, shape1.GetDim(i), shape2.GetDim(i));
            return false;
        }
    }

    return true;
}

ge::graphStatus TilingPrepareForElewise(gert::TilingParseContext *context)
{
    auto compileInfoPtr = context->GetCompiledInfo<ElewiseCompileInfo>();
    OPS_CHECK_NULL_WITH_CONTEXT(context, compileInfoPtr);
    std::unique_ptr<nlohmann::json> parsedObjectCInfo = GetCompileInfoJson(context);
    OPS_CHECK_NULL_WITH_CONTEXT(context, parsedObjectCInfo);
    compileInfoPtr->isAscendC = IsRegbaseSocVersion(context);
    if (compileInfoPtr->isAscendC) {
        fe::PlatFormInfos *platformInfoPtr = context->GetPlatformInfo();
        OPS_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
        compileInfoPtr->coreNum = ascendcPlatform.GetCoreNumAiv();
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfoPtr->ubSize);
        return ge::GRAPH_SUCCESS;
    }
    compileInfoPtr->dslCompileInfo = ParseAutoTiling(context, *parsedObjectCInfo);
    OPS_CHECK_NULL_WITH_CONTEXT(context, compileInfoPtr->dslCompileInfo);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ElewiseDSLTiling(gert::TilingContext* context, const ElewiseCompileInfo* compileInfo)
{
    OpInfo opInfo(compileInfo->dslCompileInfo.get());
    std::vector<gert::Shape> inputShapes;
    for (uint64_t i = 0; i < context->GetComputeNodeInputNum(); i++) {
        auto inputShape = context->GetInputShape(i);
        OPS_CHECK_NULL_WITH_CONTEXT(context, inputShape);
        inputShapes.push_back(ops::EnsureNotScalar(inputShape->GetStorageShape()));
    }
    auto desc = context->GetInputDesc(0);
    OPS_CHECK_NULL_WITH_CONTEXT(context, desc);
    DataType dataType = desc->GetDataType();
    opInfo.SetInputShape(&inputShapes);
    opInfo.SetInputType(&dataType);
    OP_TILING_CHECK(!DoAutoTiling(context, &opInfo),
        VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(), "call DoAutoTiling failed."), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ElewiseBaseTiling::GetPlatformInfo() {
    auto platformInfo = context_->GetPlatformInfo();
    if (platformInfo == nullptr) {
        auto compileInfoPtr = reinterpret_cast<const ElewiseCompileInfo*>(context_->GetCompileInfo());
        OP_TILING_CHECK(compileInfoPtr == nullptr, VECTOR_INNER_ERR_REPORT_TILIING(context_, "compile info is null"),
                        return ge::GRAPH_FAILED);
        coreNum = compileInfoPtr->coreNum;
        ubSize = compileInfoPtr->ubSize;
    } else {
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
        coreNum = ascendcPlatform.GetCoreNumAiv();
        uint64_t ubSizePlatForm = 0;
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatForm);
        ubSize = ubSizePlatForm;
    }
    return ge::GRAPH_SUCCESS;
}

void ElewiseBaseTiling::AdaptEleBaseTilingData(const ElewiseTilingData& elewiseTilingData,
                                               EleBaseTilingData& eleBaseTilingData) {
    eleBaseTilingData.set_scheMode(GetScheMode());
    eleBaseTilingData.set_dim0(elewiseTilingData.dim0);
    eleBaseTilingData.set_blockFormer(elewiseTilingData.blockFormer);
    eleBaseTilingData.set_blockNum(elewiseTilingData.blockNum);
    eleBaseTilingData.set_ubFormer(elewiseTilingData.ubFormer);
    eleBaseTilingData.set_ubLoopOfFormerBlock(elewiseTilingData.ubLoopOfFormerBlock);
    eleBaseTilingData.set_ubLoopOfTailBlock(elewiseTilingData.ubLoopOfTailBlock);
    eleBaseTilingData.set_ubTailOfFormerBlock(elewiseTilingData.ubTailOfFormerBlock);
    eleBaseTilingData.set_ubTailOfTailBlock(elewiseTilingData.ubTailOfTailBlock);
    eleBaseTilingData.set_elemNum(elewiseTilingData.elemNum);
}

int64_t ElewiseBaseTiling::GetScheMode() {
    return DEFAULT_SCHEMODE;
}

}  // namespace optiling
