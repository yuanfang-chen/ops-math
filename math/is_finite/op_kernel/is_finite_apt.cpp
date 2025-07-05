/* *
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

/* !
 * \file is_finite_apt.cpp
 * \brief y = abs(x) < infinity
 */
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "op_kernel/atvoss/elemwise/elementwise_sch.h"
#include "op_kernel/atvoss/atp/dfx.h"
#include "arch35/is_finite_dag.h"
#include "arch35/is_finite_struct.h"

using namespace AscendC;
using namespace IsFiniteOp;

template <uint64_t extraMode, uint64_t schMode, uint64_t dType>
__global__ __aicore__ void is_finite(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
    TPipe pipe;
    if constexpr(dType == TPL_FP16) {
        GET_TILING_DATA_WITH_STRUCT(IsFiniteRegbaseTilingData, tilingData, tiling);
        ElementwiseSch<schMode, IsFiniteDag<half>::OpDag> sch(&(tilingData.baseTiling), &pipe);
        sch.Init(x, y);
        sch.Process();
    } else if constexpr(dType == TPL_BF16) {
        GET_TILING_DATA_WITH_STRUCT(IsFiniteRegbaseTilingData, tilingData, tiling);
        ElementwiseSch<schMode, IsFiniteDag<bfloat16_t>::OpDag> sch(&(tilingData.baseTiling), &pipe);
        sch.Init(x, y);
        sch.Process();
    } else if constexpr(dType == TPL_FP32) {
        GET_TILING_DATA_WITH_STRUCT(IsFiniteRegbaseTilingData, tilingData, tiling);
        ElementwiseSch<schMode, IsFiniteDag<float>::OpDag> sch(&(tilingData.baseTiling), &pipe);
        sch.Init(x, y);
        sch.Process();
    }
    return;
}
// fixme: this comment is added for incremental build opp_kernel, please delete before submit to master.
