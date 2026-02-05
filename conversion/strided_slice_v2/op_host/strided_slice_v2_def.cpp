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
 * \file strided_slice_v2_def.cpp
 * \brief
 */
#include "register/op_def_registry.h"

namespace ops {
    class StridedSliceV2 : public OpDef {
    public:
        const std::vector<ge::DataType> baseDataType = {ge::DT_INT8, ge::DT_UINT8, ge::DT_INT16, ge::DT_UINT16,
                                                        ge::DT_INT32, ge::DT_UINT32, ge::DT_INT64, ge::DT_UINT64,
                                                        ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16, ge::DT_BOOL,
                                                        ge::DT_COMPLEX32, ge::DT_COMPLEX64, ge::DT_HIFLOAT8,
                                                        ge::DT_FLOAT8_E5M2, ge::DT_FLOAT8_E4M3FN, ge::DT_FLOAT8_E8M0,
                                                        ge::DT_INT8, ge::DT_UINT8, ge::DT_INT16, ge::DT_UINT16,
                                                        ge::DT_INT32, ge::DT_UINT32, ge::DT_INT64, ge::DT_UINT64,
                                                        ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16, ge::DT_BOOL,
                                                        ge::DT_COMPLEX32, ge::DT_COMPLEX64, ge::DT_HIFLOAT8,
                                                        ge::DT_FLOAT8_E5M2, ge::DT_FLOAT8_E4M3FN, ge::DT_FLOAT8_E8M0};
        const std::vector<ge::Format> baseFormat = {ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                                                    ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                                                    ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                                                    ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                                                    ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                                                    ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                                                    ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                                                    ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                                                    ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND};
        const std::vector<ge::DataType> attrDataType = {ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32,
                                                        ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32,
                                                        ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32,
                                                        ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32,
                                                        ge::DT_INT32, ge::DT_INT32,
                                                        ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64,
                                                        ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64,
                                                        ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64,
                                                        ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64,
                                                        ge::DT_INT64, ge::DT_INT64};
        explicit StridedSliceV2(const char* name) : OpDef(name)
        {
            this->Input("x")
                    .ParamType(REQUIRED)
                    .DataType(baseDataType)
                    .Format(baseFormat)
                    .UnknownShapeFormat(baseFormat);
            this->Input("begin")
                    .ParamType(REQUIRED)
                    .ValueDepend(OPTIONAL)
                    .DataType(attrDataType)
                    .Format(baseFormat)
                    .UnknownShapeFormat(baseFormat);
            this->Input("end")
                    .ParamType(REQUIRED)
                    .ValueDepend(OPTIONAL)
                    .DataType(attrDataType)
                    .Format(baseFormat)
                    .UnknownShapeFormat(baseFormat);
            this->Input("axes")
                    .ParamType(OPTIONAL)
                    .ValueDepend(OPTIONAL)
                    .DataType(attrDataType)
                    .Format(baseFormat)
                    .UnknownShapeFormat(baseFormat);
            this->Input("strides")
                    .ParamType(OPTIONAL)
                    .ValueDepend(OPTIONAL)
                    .DataType(attrDataType)
                    .Format(baseFormat)
                    .UnknownShapeFormat(baseFormat);
            this->Output("y")
                    .ParamType(REQUIRED)
                    .DataType(baseDataType)
                    .Format(baseFormat)
                    .UnknownShapeFormat(baseFormat);
            this->Attr("begin_mask").AttrType(OPTIONAL).Int(0);
            this->Attr("end_mask").AttrType(OPTIONAL).Int(0);
            this->Attr("ellipsis_mask").AttrType(OPTIONAL).Int(0);
            this->Attr("new_axis_mask").AttrType(OPTIONAL).Int(0);
            this->Attr("shrink_axis_mask").AttrType(OPTIONAL).Int(0);

            OpAICoreConfig aicore_config;
            aicore_config.DynamicCompileStaticFlag(true)
                .DynamicFormatFlag(false)
                .DynamicRankSupportFlag(true)
                .DynamicShapeSupportFlag(true)
                .NeedCheckSupportFlag(false)
                .ExtendCfgInfo("opFile.value", "strided_slice_v2_apt");
            this->AICore().AddConfig("ascend950", aicore_config);
            this->AICore().AddConfig("mc62cm12a", aicore_config);
        }
    };

    OP_ADD(StridedSliceV2);
} // namespace ops