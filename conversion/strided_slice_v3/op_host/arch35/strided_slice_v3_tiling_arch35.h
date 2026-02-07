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
 * \file strided_slice_v3_tiling.h
 * \brief
 */
#ifndef CANN_OPS_BUILT_IN_OP_TILING_RUNTIME_STRIDED_SLICE_V3_TILING_H_
#define CANN_OPS_BUILT_IN_OP_TILING_RUNTIME_STRIDED_SLICE_V3_TILING_H_

#include "../../../strided_slice/op_host/arch35/strided_slice_tiling_arch35.h"

namespace optiling {

REGISTER_TILING_DATA_CLASS(StridedSliceV3, StridedSliceTilingData)
REGISTER_TILING_DATA_CLASS(StridedSliceV3_100, StridedSliceMATilingData)
REGISTER_TILING_DATA_CLASS(StridedSliceV3_101, StridedSliceMALastDimTilingData)
REGISTER_TILING_DATA_CLASS(StridedSliceV3_102, StridedSliceNDDMATilingData)
REGISTER_TILING_DATA_CLASS(StridedSliceV3_103, StridedSliceNDDMATilingData)
REGISTER_TILING_DATA_CLASS(StridedSliceV3_302, StridedSliceNDDMATilingData)
REGISTER_TILING_DATA_CLASS(StridedSliceV3_303, StridedSliceNDDMATilingData)
REGISTER_TILING_DATA_CLASS(StridedSliceV3_150, StridedSliceMALast2DimTilingData)
REGISTER_TILING_DATA_CLASS(StridedSliceV3_200, StridedSliceSIMTTilingData)
REGISTER_TILING_DATA_CLASS(StridedSliceV3_201, StridedSliceSIMTTilingData)
REGISTER_TILING_DATA_CLASS(StridedSliceV3_300, StridedSliceMAGatherTilingData)
REGISTER_TILING_DATA_CLASS(StridedSliceV3_301, StridedSliceMAUB2UBTilingData)


struct SliceParameters {
    std::vector<int64_t> input;
    std::vector<int64_t> output_shape;
    std::vector<int64_t> begin_list;
    std::vector<int64_t> end_list;
    std::vector<int64_t> stride_list;
    int64_t tiling_mode = 0;
    int64_t core_num = 0;

    std::string to_string() const;
};

class StridedSliceV3Tiling : public StrideSliceTiling {
    public:
        explicit StridedSliceV3Tiling(gert::TilingContext* context) : StrideSliceTiling(context) {};
};

ge::graphStatus StridedSliceV3TilingForAscendC(gert::TilingContext* context, int64_t coreNum, int64_t ubSize,
                                               int64_t cacheLineSize, SliceParameters& param,
                                               const ge::DataType dtype);

} // namespace optiling
#endif // CANN_OPS_BUILT_IN_OP_TILING_RUNTIME_STRIDED_SLICE_V3_TILING_H_