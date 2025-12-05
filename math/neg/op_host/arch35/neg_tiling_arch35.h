/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and contiditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file neg_regbase_optiling.h
 * \brief neg_regbase_optiling h
 */

#ifndef NEG_TILING_H_
#define NEG_TILING_H_
#include "register/tilingdata_base.h"
#include "elewise_tiling.h"
namespace optiling {

BEGIN_TILING_DATA_DEF(NegTilingData)
TILING_DATA_FIELD_DEF_STRUCT(EleBaseTilingData, baseTiling);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(Neg, NegTilingData)

} // namespace optiling

#endif // NEG_TILING_H
