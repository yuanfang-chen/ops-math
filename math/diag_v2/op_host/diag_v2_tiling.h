/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2023-2024. All rights reserved.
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
 * \file diag_v2_tiling.h
 * \brief
 */
#ifndef AIR_CXX_RUNTIME_V2_OP_IMPL_DIAG_V2_H_
#define AIR_CXX_RUNTIME_V2_OP_IMPL_DIAG_V2_H_
#include <cstdint>
#include <vector>
#include "register/op_compile_info_base.h"
#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"
#include "runtime2_util.h"

namespace optiling {

#define SCALAR_UNEQUAL_SIZE16 101
#define SCALAR_EQUAL_SIZE16 102
#define ASSIST_UNEQUAL_SIZE16 103
#define ASSIST_EQUAL_SIZE16 104

constexpr int64_t SCALAR_THRESHOLD_NUM = 64;
constexpr int64_t SCALAR_MAX_WIDTH = 1024;
constexpr int64_t LEAST_NUM_PER_CORE = 64;
constexpr int64_t BLOCK_SIZE = 32;

enum class DiagV2TilingKey : int64_t {
  ASSIST_SIZE_1 = 2101,
  ASSIST_SIZE_2 = 2102,
  ASSIST_SIZE_4 = 2103,
  ASSIST_SIZE_8 = 2104,
  ASSIST_SIZE_16 = 2105,
  SCALAR_SIZE_1 = 2401,
  SCALAR_SIZE_2 = 2402,
  SCALAR_SIZE_4 = 2403,
  SCALAR_SIZE_8 = 2404
};

BEGIN_TILING_DATA_DEF(DiagV2TilingData)
  TILING_DATA_FIELD_DEF(int64_t, xWidth);
  TILING_DATA_FIELD_DEF(int64_t, xHeight);
  TILING_DATA_FIELD_DEF(int64_t, gmOffset);
  TILING_DATA_FIELD_DEF(int64_t, numOut);
  TILING_DATA_FIELD_DEF(int64_t, realCoreNum);
  TILING_DATA_FIELD_DEF(int64_t, numPerCore);
  TILING_DATA_FIELD_DEF(int64_t, tailNum);
  TILING_DATA_FIELD_DEF(int64_t, tilingKey);
  TILING_DATA_FIELD_DEF(int64_t, matrixRowLength);
  TILING_DATA_FIELD_DEF(int64_t, inputNum);  // form here for DiagFlat
  TILING_DATA_FIELD_DEF(int64_t, totalCoreNum);
  TILING_DATA_FIELD_DEF(int64_t, usedCoreNum);
  TILING_DATA_FIELD_DEF(int64_t, normalCoreHandleNum);
  TILING_DATA_FIELD_DEF(int64_t, lastCoreHandleNum);
  TILING_DATA_FIELD_DEF(int64_t, ubInputSize);
  TILING_DATA_FIELD_DEF(int64_t, ubOutputSize);
  TILING_DATA_FIELD_DEF(int64_t, diagonal);
  TILING_DATA_FIELD_DEF(int64_t, workspaceSize);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(DiagV2, DiagV2TilingData)
REGISTER_TILING_DATA_CLASS(DiagFlat, DiagV2TilingData)

struct DiagV2CompileInfo {
  int32_t totalCoreNum = 0;
  uint64_t ubSizePlatForm = 0;
};

ge::graphStatus TilingDiagFlat(gert::TilingContext* context);

inline static int64_t CeilDiv(int64_t value, int64_t factor)
{
    int64_t valueNum = 0;
    if (factor == 0) {
        return value;
    }
    if (value % factor == 0) {
        valueNum = value / factor;
    } else {
        valueNum = value / factor + 1;
    }
    return valueNum;
}

}  // namespace optiling
#endif  // AIR_CXX_RUNTIME_V2_OP_IMPL_DIAG_V2_H_
