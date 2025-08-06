/**
 * Copyright(c) Huawei Technologies Co., Ltd.2025. All rights reserved.
 * This File is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License");
 * Please refer to the Licence for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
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

class IsFiniteRegbaseTiling
{
public:
    explicit IsFiniteRegbaseTiling(gert::TilingContext* context) : tilingContext(context) {};
    ge::graphStatus RunTiling();

protected:
    ge::graphStatus CalcOutputDtype();
    ge::graphStatus CalcInputDtype();
    ge::graphStatus CheckShape();
    ge::graphStatus SetTilingData();

private:
    IsFiniteRegbaseTilingData tiling;
    uint64_t dType = 0;
    gert::TilingContext* tilingContext;
    ge::DataType inputDtype;
    ge::DataType outputDtype;
};
} // namespace optiling
#endif // OPS_BUILD_IN_OP_TILING_RUNTIME_IS_FINITE_REGBASE_OPTILING_H