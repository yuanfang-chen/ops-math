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
 * \file real_tiling_arch35.h
 * \brief Real operator tiling interface for arch35
 */
#ifndef OPS_MATH_REAL_OP_HOST_REAL_TILING_ARCH35_H
#define OPS_MATH_REAL_OP_HOST_REAL_TILING_ARCH35_H

#include "register/tilingdata_base.h"
#include "atvoss/elewise/elewise_tiling.h"
#include "../../op_kernel/real_struct.h"

using namespace RealNs;

namespace optiling {
using namespace Ops::Base;

struct RealCompileInfo {
    uint64_t coreNum = 0;
    uint64_t ubSize = 0;
};

class RealTiling {
public:
    explicit RealTiling(gert::TilingContext *context) : tilingContext(context){};
    ge::graphStatus RunTiling();

protected:
    ge::graphStatus CalcOutputDtype();
    ge::graphStatus SetTilingData();

private:
    gert::TilingContext *tilingContext;
    ge::DataType outputDtype;
    ge::DataType inputDtype;
    RealTilingData* tiling;
};

}  // namespace optiling
#endif  // OPS_MATH_REAL_OP_HOST_REAL_TILING_ARCH35_H
