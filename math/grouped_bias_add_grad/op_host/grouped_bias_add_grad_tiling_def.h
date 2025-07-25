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
 * \file grouped_bias_add_grad_tiling_def.h
 * \brief
 */

#ifndef GROUPED_BIAS_ADD_GRAD_TILING_DEF_H
#define GROUPED_BIAS_ADD_GRAD_TILING_DEF_H

#include <cstdint>
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(GroupedBiasAddGradTilingData)
TILING_DATA_FIELD_DEF(uint32_t, usedCoreNum);           // 使用的核数
TILING_DATA_FIELD_DEF(uint32_t, normalCoreNum);         // 整核个数
TILING_DATA_FIELD_DEF(uint32_t, normalCoreProcessNum);  // 整核处理的GH大小
TILING_DATA_FIELD_DEF(uint32_t, tailCoreProcessNum);    // 尾核处理的GH大小
TILING_DATA_FIELD_DEF(int64_t, wsUnitNum);              // workspace上每个核存放ub累加结果个数
TILING_DATA_FIELD_DEF(int64_t, dimG);
TILING_DATA_FIELD_DEF(int64_t, dimC);
TILING_DATA_FIELD_DEF(int64_t, dimH);
TILING_DATA_FIELD_DEF(int64_t, dimGB);
TILING_DATA_FIELD_DEF(uint32_t, baseH);     // 单次ub处理的H方向个数
TILING_DATA_FIELD_DEF(uint32_t, baseC);     // 单次ub处理的C方向个数
TILING_DATA_FIELD_DEF(uint32_t, loopCNum);  // 每个核的ub循环次数
TILING_DATA_FIELD_DEF(int32_t, groupIdxType);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(GroupedBiasAddGrad, GroupedBiasAddGradTilingData)
}  // namespace optiling
#endif  // GROUPED_BIAS_ADD_GRAD_TILING_DEF_H