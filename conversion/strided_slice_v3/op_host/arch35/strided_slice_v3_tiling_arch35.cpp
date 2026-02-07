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
 * \file strided_slice_v3_tiling.cc
 * \brief
 */
#include "strided_slice_v3_tiling_arch35.h"

namespace optiling {

void VectorToShape(const std::vector<int64_t>& vec, gert::Shape& shape)
{
    shape.SetDimNum(static_cast<size_t>(vec.size()));
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        shape.SetDim(i, vec[i]);
    }
}

void ConvertSliceParameters(const SliceParameters& param, SliceParametersRuntime2& sliceParam)
{
    VectorToShape(param.input, sliceParam.inputShape);
    VectorToShape(param.output_shape, sliceParam.outputShape);
    VectorToShape(param.begin_list, sliceParam.beginList);
    VectorToShape(param.end_list, sliceParam.endList);
    VectorToShape(param.stride_list, sliceParam.strideList);

    sliceParam.tilingMode = param.tiling_mode;
    sliceParam.coreNum = param.core_num;
}

ge::graphStatus StridedSliceV3TilingForAscendC(gert::TilingContext* context, int64_t coreNum, int64_t ubSize,
                                               int64_t cacheLineSize, SliceParameters& param,
                                               const ge::DataType dtype)
{
    OP_LOGD(context->GetNodeName(), "Enter StridedSliceV3TilingForAscendC.");

    StridedSliceV3Tiling tilingImpl(context);
    SliceParametersRuntime2 sliceParam;
    ConvertSliceParameters(param, sliceParam);
    if (tilingImpl.Init(coreNum, ubSize, cacheLineSize, sliceParam, dtype) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context->GetNodeName(), "StridedSliceV3TilingForAscendC init failed.");
        return ge::GRAPH_FAILED;
    }
    return tilingImpl.RunStrideSliceTiling();
}
} // namespace optiling