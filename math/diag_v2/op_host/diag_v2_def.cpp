/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2024. All rights reserved.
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
 * \file diag_v2_def.cpp
 * \brief
 */
#include <cstdint>
#include "register/op_def_registry.h"

namespace ops {
    class DiagV2 : public OpDef {
    public:
        DiagV2(const char* name) : OpDef(name)
        {
            this->Input("x")
                    .ParamType(REQUIRED)
                    .DataType({ge::DT_INT8, ge::DT_UINT8, ge::DT_INT16, ge::DT_UINT16,
                               ge::DT_INT32, ge::DT_UINT32, ge::DT_INT64, ge::DT_UINT64,
                               ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_DOUBLE,
                               ge::DT_BOOL, ge::DT_COMPLEX64})
                    .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                             ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                             ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                             ge::FORMAT_ND, ge::FORMAT_ND});
            this->Output("y")
                    .ParamType(REQUIRED)
                    .DataType({ge::DT_INT8, ge::DT_UINT8, ge::DT_INT16, ge::DT_UINT16,
                               ge::DT_INT32, ge::DT_UINT32, ge::DT_INT64, ge::DT_UINT64,
                               ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_DOUBLE,
                               ge::DT_BOOL, ge::DT_COMPLEX64})
                    .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                             ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                             ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                             ge::FORMAT_ND, ge::FORMAT_ND});
            this->Attr("diagonal")
                    .AttrType(OPTIONAL)
                    .Int(0);
            this->AICore().AddConfig("ascend910");
            this->AICore().AddConfig("ascend310p");

        OpAICoreConfig config;
        config.DynamicCompileStaticFlag(true)
        .DynamicRankSupportFlag(true)
        .DynamicShapeSupportFlag(true);
        config.Input("x")
                .ParamType(REQUIRED)
                .DataType({ge::DT_INT8, ge::DT_UINT8, ge::DT_INT16, ge::DT_UINT16,
                            ge::DT_INT32, ge::DT_UINT32, ge::DT_INT64, ge::DT_UINT64,
                            ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16, ge::DT_DOUBLE,
                            ge::DT_BOOL, ge::DT_COMPLEX64})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                            ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                            ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                            ge::FORMAT_ND, ge::FORMAT_ND});
        config.Output("y")
                .ParamType(REQUIRED)
                .DataType({ge::DT_INT8, ge::DT_UINT8, ge::DT_INT16, ge::DT_UINT16,
                            ge::DT_INT32, ge::DT_UINT32, ge::DT_INT64, ge::DT_UINT64,
                            ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16, ge::DT_DOUBLE,
                            ge::DT_BOOL, ge::DT_COMPLEX64})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                            ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                            ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                            ge::FORMAT_ND, ge::FORMAT_ND});
        this->AICore().AddConfig("ascend910b", config);
        this->AICore().AddConfig("ascend910_93", config);        
        }
    };

    OP_ADD(DiagV2);
}