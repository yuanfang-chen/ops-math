/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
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
 * \file strided_slice_v2_tiling.h
 * \brief
 */
#ifndef CANN_OPS_BUILT_IN_OP_TILING_RUNTIME_STRIDED_SLICE_V2_TILING_H_
#define CANN_OPS_BUILT_IN_OP_TILING_RUNTIME_STRIDED_SLICE_V2_TILING_H_

#include <string>
#include "../../../built-in/op_tiling/op_tiling_util.h"
#include "../../../../common/inc/op_api/op_util.h"
#include "../../strided_slice/op_host/strided_slice_tiling.h"
#include "../../../strided_slice/op_host/arch35/strided_slice_tiling_arch35.h"

namespace optiling {
REGISTER_TILING_DATA_CLASS(StridedSliceV2, StridedSliceTilingData)
REGISTER_TILING_DATA_CLASS(StridedSliceV2_100, StridedSliceMATilingData)
REGISTER_TILING_DATA_CLASS(StridedSliceV2_101, StridedSliceMALastDimTilingData)
REGISTER_TILING_DATA_CLASS(StridedSliceV2_102, StridedSliceNDDMATilingData)
REGISTER_TILING_DATA_CLASS(StridedSliceV2_103, StridedSliceNDDMATilingData)
REGISTER_TILING_DATA_CLASS(StridedSliceV2_302, StridedSliceNDDMATilingData)
REGISTER_TILING_DATA_CLASS(StridedSliceV2_303, StridedSliceNDDMATilingData)
REGISTER_TILING_DATA_CLASS(StridedSliceV2_150, StridedSliceMALast2DimTilingData)
REGISTER_TILING_DATA_CLASS(StridedSliceV2_200, StridedSliceSIMTTilingData)
REGISTER_TILING_DATA_CLASS(StridedSliceV2_201, StridedSliceSIMTTilingData)
REGISTER_TILING_DATA_CLASS(StridedSliceV2_300, StridedSliceMAGatherTilingData)
REGISTER_TILING_DATA_CLASS(StridedSliceV2_301, StridedSliceMAUB2UBTilingData)

struct StridedSliceV2CompileInfo {
    int32_t blockDim {-1};
    int32_t ubSize {0};
    int32_t coreNum {0};
    uint32_t cacheLineSize {0};
    bool isAscendc{false};
    std::string to_string() const
    {
        std::string str = "blockDim: " + std::to_string(blockDim);
        str += " ubSize: " + std::to_string(ubSize);
        return str;
    }
};

class StridedSliceV2Tiling : public StrideSliceTiling {
    public:
        explicit StridedSliceV2Tiling(gert::TilingContext* context) : StrideSliceTiling(context) {};
};
}

#endif // CANN_OPS_BUILT_IN_OP_TILING_RUNTIME_STRIDED_SLICE_V2_TILING_H_
