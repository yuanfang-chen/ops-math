/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file add_example_tiling.h
 * \brief
 */
#ifndef ADD_EXAMPLE_TILING_H
#define ADD_EXAMPLE_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {

// tiling data 中定义任何期望在cpu侧计算的值，然后传给npu侧使用。减少npu侧运行时计算。
BEGIN_TILING_DATA_DEF(AddExampleTilingData)
TILING_DATA_FIELD_DEF(int64_t, totalLength);
TILING_DATA_FIELD_DEF(int64_t, tileNum);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(AddExample, AddExampleTilingData)
} // namespace optiling
#endif // ADD_EXAMPLE_TILING_H