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
 * \file hans_encode_tiling.h
 * \brief
 */
#ifndef OPS_BUILD_IN_OP_TILING_RUNTIME_HANS_ENCODE_TILING_H
#define OPS_BUILD_IN_OP_TILING_RUNTIME_HANS_ENCODE_TILING_H
#include "register/tilingdata_base.h"

namespace optiling {

struct HansEncodeCompileInfo {};

BEGIN_TILING_DATA_DEF(HansEncodeTilingData)
TILING_DATA_FIELD_DEF(int64_t, processCoreDim);
TILING_DATA_FIELD_DEF(int64_t, processLoopPerCore);
TILING_DATA_FIELD_DEF(int64_t, processLoopLastCore);
TILING_DATA_FIELD_DEF(int64_t, fixedLengthPerCore);
TILING_DATA_FIELD_DEF(int64_t, fixedLengthLastCore);
TILING_DATA_FIELD_DEF(int64_t, varLength);
TILING_DATA_FIELD_DEF(bool, statistic);
TILING_DATA_FIELD_DEF(bool, reshuff);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(HansEncode, HansEncodeTilingData)
}  // namespace optiling

#endif
