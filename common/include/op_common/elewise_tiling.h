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
 * \file elewise_tiling.h
 * \brief
 */
#ifndef AIR_CXX_RUNTIME_V2_OP_IMPL_ELEWISE_TILING_H_
#define AIR_CXX_RUNTIME_V2_OP_IMPL_ELEWISE_TILING_H_

#include <vector>
#include "limits"
#include "tiling_base.h"
#include "runtime2_util.h"
#include "register/tilingdata_base.h"

namespace optiling {

constexpr uint64_t OP_KEY_OFFSET = 100000000000000;
constexpr int64_t BITS_NUM = 8;
constexpr int64_t DEFAULT_SCHEMODE = 1;

enum class BITS_SIZE {
    BITS1_SIZE = 1,
    BITS8_SIZE = 8,
    BITS16_SIZE = 16,
    BITS32_SIZE = 32,
    BITS64_SIZE = 64
};

struct ComputeParams {
    int64_t maxDtypeBits;
    int64_t minDtypeBits;
    std::vector<int64_t> extraSize;
    std::vector<int64_t> bufferDivisor;
};

struct ElewiseTilingParams {
    int64_t coreNum;
    gert::Shape shape;
    int64_t ubSize;
    std::map<uint64_t, ComputeParams> computeMap;
};

struct ElewiseCompileInfo {
    std::shared_ptr<AutoTilingCompileInfo> dslCompileInfo;
    bool isAscendC{false};
    uint64_t coreNum = 0;
    uint64_t ubSize = 0;
};

struct ElewiseTilingData {
    uint64_t innerKey;
    int64_t dim0;
    int64_t ubFormer;
    int64_t blockFormer;
    int64_t blockNum;
    int64_t ubLoopOfFormerBlock;
    int64_t ubLoopOfTailBlock;
    int64_t ubTailOfFormerBlock;
    int64_t ubTailOfTailBlock;
    int64_t elemNum;
};

BEGIN_TILING_DATA_DEF(EleBaseTilingData)
TILING_DATA_FIELD_DEF(int64_t, scheMode);
TILING_DATA_FIELD_DEF(int64_t, dim0);
TILING_DATA_FIELD_DEF(int64_t, blockFormer);
TILING_DATA_FIELD_DEF(int64_t, blockNum);
TILING_DATA_FIELD_DEF(int64_t, ubFormer);
TILING_DATA_FIELD_DEF(int64_t, ubLoopOfFormerBlock);
TILING_DATA_FIELD_DEF(int64_t, ubLoopOfTailBlock);
TILING_DATA_FIELD_DEF(int64_t, ubTailOfFormerBlock);
TILING_DATA_FIELD_DEF(int64_t, ubTailOfTailBlock);
TILING_DATA_FIELD_DEF(int64_t, elemNum);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(EleBaseTilingDataOp, EleBaseTilingData);

class ElewiseBaseTiling {
  public:
    explicit ElewiseBaseTiling(gert::TilingContext* context) : context_(context) {
    }

    template <typename OpDag, bool CheckShape = true>
    ge::graphStatus DoTiling(EleBaseTilingData& eleTilingData, int64_t extraSize = 0, int64_t extraBufferNum = 0);

  private:
    int64_t GetScheMode();
    ge::graphStatus GetPlatformInfo();
    template <bool CheckShape = true>
    ge::graphStatus GetShapeInfo();
    void AdaptEleBaseTilingData(const ElewiseTilingData& elewiseTilingData, EleBaseTilingData& eleBaseTilingData);
    gert::TilingContext* context_{nullptr};
    uint64_t coreNum{0};
    uint64_t ubSize{0};
    gert::Shape shape;
};

ge::graphStatus TilingPrepareForElewise(gert::TilingParseContext* context);

ge::graphStatus ElewiseDSLTiling(gert::TilingContext* context, const ElewiseCompileInfo* compileInfo);

ge::graphStatus ElewiseTiling(const ElewiseTilingParams& elewiseTilingParams, ElewiseTilingData& elewiseTilingData);

bool IsSameElewiseShape(const gert::Shape&, const gert::Shape&);

template <bool CheckShape>
ge::graphStatus ElewiseBaseTiling::GetShapeInfo() {
    auto outputShape = context_->GetOutputShape(0);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, outputShape);
    shape = outputShape->GetStorageShape();
    if (!CheckShape) {
        return ge::GRAPH_SUCCESS;
    }
    for (uint64_t i = 0; i < context_->GetComputeNodeInputNum(); i++) {
        auto inputShape = context_->GetInputShape(i);
        OPS_CHECK_NULL_WITH_CONTEXT(context_, inputShape);
        auto storageShape = inputShape->GetStorageShape();
        if (!IsSameElewiseShape(shape, storageShape)) {
            VECTOR_INNER_ERR_REPORT_TILIING(context_, "Input[%lu] shape is not equal with output shape", i);
            return ge::GRAPH_FAILED;
        }
    }
    return ge::GRAPH_SUCCESS;
}

template <typename OpDag, bool CheckShape>
ge::graphStatus ElewiseBaseTiling::DoTiling(EleBaseTilingData& eleTilingData, int64_t extraSize, int64_t extraBufferNum) {
    auto status = GetPlatformInfo();
    if (status != ge::GRAPH_SUCCESS) {
        VECTOR_INNER_ERR_REPORT_TILIING(context_, "Get platform info failed.");
        return ge::GRAPH_FAILED;
    }
    status = GetShapeInfo<CheckShape>();
    if (status != ge::GRAPH_SUCCESS) {
        VECTOR_INNER_ERR_REPORT_TILIING(context_, "Get shape info faild.");
        return ge::GRAPH_FAILED;
    }
    ComputeParams params;
    params.maxDtypeBits = OpDag::MaxDtypeBytes * BITS_NUM;
    params.minDtypeBits = OpDag::MinDtypeBytes * BITS_NUM;
    params.extraSize = {extraSize};
    params.bufferDivisor = {(OpDag::BufferNum + extraBufferNum) * params.maxDtypeBits};

    ElewiseTilingParams elewiseTilingParams;
    elewiseTilingParams.shape = shape;
    elewiseTilingParams.coreNum = coreNum;
    elewiseTilingParams.ubSize = ubSize;
    elewiseTilingParams.computeMap = {{0, params}};
    ElewiseTilingData elewiseTilingData;
    status = ElewiseTiling(elewiseTilingParams, elewiseTilingData);
    if (status != ge::GRAPH_SUCCESS) {
        VECTOR_INNER_ERR_REPORT_TILIING(context_, "Do elewise tiling failed.");
        return ge::GRAPH_FAILED;
    }
    AdaptEleBaseTilingData(elewiseTilingData, eleTilingData);
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling
#endif  // AIR_CXX_RUNTIME_V2_OP_IMPL_ELEWISE_TILING_H_
