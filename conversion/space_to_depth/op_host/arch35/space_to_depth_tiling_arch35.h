/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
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
 * \file space_to_depth_tiling.h
 * \brief tiling for SpaceToDepth
 */

#ifndef AIR_CXX_RUNTIME_V2_OP_IMPL_SPACE_TO_DEPTH_H
#define AIR_CXX_RUNTIME_V2_OP_IMPL_SPACE_TO_DEPTH_H

#include "conversion/transpose/op_host/arch35/transpose_tiling_base.h"
#include "conversion/transpose/op_host/arch35/transpose_tiling_arch35.h"
#include "register/tilingdata_base.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(SpaceToDepthTilingData)
TILING_DATA_FIELD_DEF_STRUCT(TransposeOpTilingData, transposeOpTiling);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(SpaceToDepth, SpaceToDepthTilingData);

struct SpaceToDepthCompileInfo {
    TransposeCompilerInfo transposeCompilerInfo;
};

ge::graphStatus SpaceToDepthTilingForAscendC(gert::TilingContext* context,
                                             const TransposeCompilerInfo* transposeCompileInfo);

class SpaceToDepthTiling {
public:
    explicit SpaceToDepthTiling(gert::TilingContext* context) : tilingContext_(context) {};
    ge::graphStatus ParametersVerifying();
    void ProcessShapeInfo(ShapeInfo& shapeInfo);

private:
    ParamInfo paramInfo_;
    gert::TilingContext* tilingContext_ = nullptr;
    int64_t nchwPerm_[DIM_SIX] = {0, 1, 3, 5, 2, 4};
    int64_t nhwcPerm_[DIM_SIX] = {0, 1, 3, 2, 4, 5};
};
}  // namespace optiling
#endif