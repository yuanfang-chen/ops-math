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
 * \file is_finite_regbase_optiling.h
 * \brief
 */
#ifndef OPS_BUILD_IN_OP_TILING_RUNTIME_IS_FINITE_REGBASE_OPTILING_H
#define OPS_BUILD_IN_OP_TILING_RUNTIME_IS_FINITE_REGBASE_OPTILING_H

#include "elewise_tiling.h"
#include "register/tilingdata_base.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(IsFiniteRegbaseTilingData)
    TILING_DATA_FIELD_DEF_STRUCT(EleBaseTilingData, baseTiling);
END_TILING_DATA_DEF;
    
REGISTER_TILING_DATA_CLASS(IsFinite_6, IsFiniteRegbaseTilingData);
REGISTER_TILING_DATA_CLASS(IsFinite_10, IsFiniteRegbaseTilingData);
REGISTER_TILING_DATA_CLASS(IsFinite_14, IsFiniteRegbaseTilingData);

class IsFiniteRegbaseTiling {
public:
    explicit IsFiniteRegbaseTiling(gert::TilingContext *context) : tilingContext(context){};
    ge::graphStatus RunTiling();
    
protected:
    ge::graphStatus CalcOutputDtype();
    ge::graphStatus CalcInputDtype();
    ge::graphStatus CheckShape();
    ge::graphStatus SetTilingData();
    
private:
    IsFiniteRegbaseTilingData tiling;
    uint64_t dType = 0;
    gert::TilingContext *tilingContext;
    ge::DataType inputDtype;
    ge::DataType outputDtype;
};
} // namespace optiling
#endif  // OPS_BUILD_IN_OP_TILING_RUNTIME_IS_FINITE_REGBASE_OPTILING_H