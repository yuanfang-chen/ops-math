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
 * \file is_inf_tiling_arch35.h
 * \brief
 */
#ifndef OPS_BUILD_IN_OP_TILING_RUNTIME_IS_INF_REGBASE_OPTILING_H
#define OPS_BUILD_IN_OP_TILING_RUNTIME_IS_INF_REGBASE_OPTILING_H

#include "register/tilingdata_base.h"
#include "elewise_tiling.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(IsInfRegbaseTilingData)
TILING_DATA_FIELD_DEF_STRUCT(EleBaseTilingData, baseTiling);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(IsInf_101, IsInfRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(IsInf_102, IsInfRegbaseTilingData)
REGISTER_TILING_DATA_CLASS(IsInf_103, IsInfRegbaseTilingData)

class IsInfRegbaseTiling
{
public:
    explicit IsInfRegbaseTiling(gert::TilingContext* context) : tilingContext(context) {};
    ge::graphStatus RunTiling();
    IsInfRegbaseTilingData tiling;

protected:
    ge::graphStatus CalcOutputDtype();
    ge::graphStatus CalcInputDtype();
    ge::graphStatus CheckShape();
    ge::graphStatus SetTilingData();

private:
    gert::TilingContext* tilingContext;
    ge::DataType inputDtype;
    ge::DataType outputDtype;
};
} // namespace optiling
#endif // OPS_BUILD_IN_OP_TILING_RUNTIME_IS_INF_REGBASE_OPTILING_H