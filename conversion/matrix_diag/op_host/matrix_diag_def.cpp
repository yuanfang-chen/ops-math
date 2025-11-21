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
 * \file matrix_diag_def.cpp
 * \brief
 */
#include "register/op_def_registry.h"

namespace ops {
    static const std::vector<ge::DataType> valueDataType = {
        ge::DT_INT8,   ge::DT_UINT8,     ge::DT_INT16,    ge::DT_UINT16,      ge::DT_INT32,        ge::DT_UINT32,
        ge::DT_INT64,  ge::DT_UINT64,    ge::DT_BOOL,     ge::DT_FLOAT16,     ge::DT_BF16,         ge::DT_FLOAT,
        ge::DT_COMPLEX64, ge::DT_HIFLOAT8, ge::DT_FLOAT8_E5M2, ge::DT_FLOAT8_E4M3FN
    };

    static const std::vector<ge::Format> dataFormat = {
        ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
        ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
        ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND
    };

    class MatrixDiag : public OpDef {
    public:
        explicit MatrixDiag(const char* name) : OpDef(name)
        {
            this->Input("x")
                    .ParamType(REQUIRED)
                    .DataType(valueDataType)
                    .Format(dataFormat)
                    .UnknownShapeFormat(dataFormat);
            this->Output("y")
                    .ParamType(REQUIRED)
                    .DataType(valueDataType)
                    .Format(dataFormat)
                    .UnknownShapeFormat(dataFormat);

            OpAICoreConfig aicore_config;                
            aicore_config.DynamicCompileStaticFlag(true)
                .DynamicFormatFlag(false)
                .DynamicRankSupportFlag(true)
                .DynamicShapeSupportFlag(true)
                .NeedCheckSupportFlag(false)
                .ExtendCfgInfo("opFile.value", "matrix_diag_apt");

            this->AICore().AddConfig("ascend910_95", aicore_config);
        }
    };

    OP_ADD(MatrixDiag);
} // namespace ops