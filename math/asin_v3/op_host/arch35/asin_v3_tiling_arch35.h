/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file asin_v3_tiling_arch35.h
 * \brief Tiling header for asin_v3 operator (arch35)
 */

#ifndef OPS_MATH_ASIN_V3_OP_HOST_ASIN_V3_TILING_ARCH35_H
#define OPS_MATH_ASIN_V3_OP_HOST_ASIN_V3_TILING_ARCH35_H

#include "register/tilingdata_base.h"
#include "atvoss/elewise/elewise_tiling.h"
#include "../../op_kernel/arch35/asin_v3_tiling_data.h"

using namespace AsinV3Ns;

namespace optiling {
using namespace Ops::Base;

struct AsinV3CompileInfo {
    uint64_t coreNum = 0;
    uint64_t ubSize = 0;
};

class AsinV3Tiling {
public:
    explicit AsinV3Tiling(gert::TilingContext *context) : tilingContext(context) {};
    ge::graphStatus RunTiling();

protected:
    ge::graphStatus CalcOutputDtype();
    ge::graphStatus SetTilingData();

private:
    gert::TilingContext *tilingContext;
    ge::DataType outputDtype = ge::DT_UNDEFINED;
    ge::DataType inputDtype = ge::DT_UNDEFINED;
    AsinV3TilingData* tiling = nullptr;
};

}  // namespace optiling

#endif  // OPS_MATH_ASIN_V3_OP_HOST_ASIN_V3_TILING_ARCH35_H
