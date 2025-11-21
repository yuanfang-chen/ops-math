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
 * \file matrix_diag_apt.cpp
 * \brief MatrixDiag implementation
 */

#include <type_traits>
#include "arch35/matrix_diag_simt.h"
#include "arch35/matrix_diag_tensor_move.h"
#include "arch35/matrix_diag_tiling_data_struct.h"
#include "arch35/matrix_diag_scatter_lower.h"
#include "arch35/matrix_diag_scatter_high_slice_yUB.h"
#include "arch35/matrix_diag_scatter_high_slice_batch.h"

using namespace AscendC;
using namespace MatrixDiagAsc;

extern "C" __global__ __aicore__ void matrix_diag(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    constexpr auto b8 = sizeof(uint8_t);
    constexpr auto b16 = sizeof(uint16_t);
    constexpr auto b32 = sizeof(uint32_t);
    constexpr auto b64 = sizeof(uint64_t);
    constexpr auto tSize = sizeof(DTYPE_X);
    using DTYPE_X_ =
        std::conditional_t<tSize != b32,
                           std::conditional_t<tSize == b8, uint8_t,
                                              std::conditional_t<tSize == b16, uint16_t,
                                                                 std::conditional_t<tSize == b64, uint64_t, DTYPE_X>>>,
                           DTYPE_X>;

    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(MatrixDiagSimtTilingData);

    SetSysWorkspace(workspace);

    TPipe pipe;
    if (TILING_KEY_IS(TILING_KEY_SIMT)) {
        GET_TILING_DATA_WITH_STRUCT(MatrixDiagSimtTilingData, tilingData, tiling);
        MatrixDiagSIMT<DTYPE_X_> op;
        op.Init(x, y, &tilingData, &pipe);
        op.Process();
    }
    else if (TILING_KEY_IS(TILING_KEY_PURE_COPY)) {
        GET_TILING_DATA_WITH_STRUCT(MatrixDiagPureCopyTilingData, tilingData, tiling);
        MatrixDiagTensorMove<DTYPE_X_> op;
        op.Init(x, y, &tilingData, &pipe);
        op.Process();
    }
    else if (TILING_KEY_IS(TILING_KEY_SCATTER_LOW)){
        GET_TILING_DATA_WITH_STRUCT(MatrixDiagScatterTilingData, tilingData, tiling);
        if constexpr (tSize == b8) {
        MatrixDiagScatterLower<uint8_t, uint16_t, int16_t> op;
        op.Init(x, y, &tilingData, &pipe);
        op.Process();
        }
        if constexpr (tSize == b16) {
            MatrixDiagScatterLower<uint16_t, uint16_t, int16_t> op;
            op.Init(x, y, &tilingData, &pipe);
            op.Process();
        }
        if constexpr (tSize == b32) {
            MatrixDiagScatterLower<uint32_t, uint32_t, int32_t> op;
            op.Init(x, y, &tilingData, &pipe); 
            op.Process();
        }
        if constexpr (tSize == b64) {
            MatrixDiagScatterLower<uint64_t, uint64_t, int64_t> op;
            op.Init(x, y, &tilingData, &pipe);
            op.Process();
        }
    }
    else if (TILING_KEY_IS(TILING_KEY_SCATTER_HIGH)) {
        GET_TILING_DATA_WITH_STRUCT(MatrixDiagScatterTilingData, tilingData, tiling);

        if constexpr (tSize == b8) {
            MatrixDiagSliceBatch<uint8_t, uint16_t> op;
            op.Init(x, y, &tilingData, &pipe);
            op.Process();
        } else if constexpr (tSize == b16) {
            MatrixDiagSliceBatch<uint16_t, uint16_t> op;
            op.Init(x, y, &tilingData, &pipe);
            op.Process();
        } else if constexpr (tSize == b32) {
            MatrixDiagSliceBatch<uint32_t, uint32_t> op;
            op.Init(x, y, &tilingData, &pipe);
            op.Process();
        } else if constexpr (tSize == b64) {
            MatrixDiagSliceBatch<uint64_t, uint64_t> op;
            op.Init(x, y, &tilingData, &pipe);
            op.Process();
        }
    } 
    else if (TILING_KEY_IS(TILING_KEY_SCATTER_LARGE)) {
        GET_TILING_DATA_WITH_STRUCT(MatrixDiagScatterLargeTilingData, tilingData, tiling);

        if constexpr (tSize == b8) {
            MatrixDiagSliceYUb<uint8_t, uint16_t> op;
            op.Init(x, y, &tilingData, &pipe);
            op.Process();
        } else if constexpr (tSize == b16) {
            MatrixDiagSliceYUb<uint16_t, uint16_t> op;
            op.Init(x, y, &tilingData, &pipe);
            op.Process();
        } else if constexpr (tSize == b32) {
            MatrixDiagSliceYUb<uint32_t, uint32_t> op;
            op.Init(x, y, &tilingData, &pipe);
            op.Process();
        } else if constexpr (tSize == b64) {
            MatrixDiagSliceYUb<uint64_t, uint64_t> op;
            op.Init(x, y, &tilingData, &pipe);
            op.Process();
        }
    }
}
