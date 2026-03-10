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
 * \file atan_apt.cpp
 * \brief atan kernel
 */

 #include "kernel_operator.h"
 #include "v35/atan_dag.h"
 #include "v35/atan_struct.h"
 #include "op_kernel/atvoss/elemwise/elewise_sch.h"
 
 using namespace AscendC;
 
 template <uint64_t schMode, uint64_t dType>
 __global__ __aicore__ void atan(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
 {
     KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
     REGISTER_TILING_DEFAULT(EleBaseTilingDataV2);
     GET_TILING_DATA_WITH_STRUCT(EleBaseTilingDataV2, tilingData, tiling);
     TPipe pipe;
     
     if constexpr(dType == TPL_FP16) {
         ElementwiseSch<schMode, AtanOp::AtanDag<half>::OpDag> sch(&tilingData, &pipe);
         sch.Init(x, y);
         sch.Process();
     } else if constexpr(dType == TPL_BF16) {
         ElementwiseSch<schMode, AtanOp::AtanDag<bfloat16_t>::OpDag> sch(&tilingData, &pipe);
         sch.Init(x, y);
         sch.Process();
     } else if constexpr(dType == TPL_FP32) {
         ElementwiseSch<schMode, AtanOp::AtanDag<float>::OpDag> sch(&tilingData, &pipe);
         sch.Init(x, y);
         sch.Process();
     }
     return;
 }