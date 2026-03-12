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
 * \file pad_v3_grad.cpp
 * \brief pad_v3_grad kernel
 */

 #include "arch35/pad_v3_grad_struct.h"


#include "op_kernel/platform_util.h"
#include "kernel_operator.h"

#include "arch35/pad_grad_mirror_simt.h"

using namespace PadV3Grad;
using namespace AscendC;

#define CONSTANT_SIMT_BRANCH 20000
#define CONSTANT_SIMT_BIG_SIZE_BRANCH 20001

#define EDGE_SIMT_BRANCH 23000
#define EDGE_SIMT_BIG_SIZE_BRANCH 23001

#define REFLECT_SIMT_BRANCH 21000
#define REFLECT_SIMT_BIG_SIZE_BRANCH 21001

#define SYMMETRIC_SIMT_BRANCH 22000
#define SYMMETRIC_SIMT_BIG_SIZE_BRANCH 22001

#define CIRCULAR_SIMT_BRANCH 24000
#define CIRCULAR_SIMT_BIG_SIZE_BRANCH 24001

template <typename T, int32_t KEY>
__aicore__ inline void LaunchKernelPadGradMirrorSimt(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    TPipe pipe;
    GET_TILING_DATA_WITH_STRUCT(PadV3GradACTilingData, tilingData, tiling);
    PadGradMirrorSimt<T, KEY> op;
    op.Init(x, y, &tilingData);
    op.Process(tiling);
}

extern "C" __global__ __aicore__ void pad_v3_grad(GM_ADDR x, GM_ADDR paddings, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(PadV3GradACTilingData);
}




// /**
//  * Copyright (c) 2026 Huawei Technologies Co., Ltd.
//  * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
//  * CANN Open Software License Agreement Version 2.0 (the "License").
//  * Please refer to the License for details. You may not use this file except in compliance with the License.
//  * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
//  * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
//  * See LICENSE in the root of the software repository for the full text of the License.
//  */

// /*!
//  * \file pad_v3_grad.cpp
//  * \brief pad_v3_grad kernel
//  */

//  #include "arch35/pad_v3_grad_struct.h"

// #include "op_kernel/platform_util.h"
// #include "kernel_operator.h"

// #include "arch35/pad_grad_mirror_simt.h"
// // #include "arch35/pad_grad.h"

// using namespace AscendC;
// using namespace PadV3Grad;

// #define CONSTANT_SIMT_BRANCH 20000
// #define CONSTANT_SIMT_BIG_SIZE_BRANCH 20001

// #define EDGE_SIMT_BRANCH 23000
// #define EDGE_SIMT_BIG_SIZE_BRANCH 23001

// #define REFLECT_SIMT_BRANCH 21000
// #define REFLECT_SIMT_BIG_SIZE_BRANCH 21001

// #define SYMMETRIC_SIMT_BRANCH 22000
// #define SYMMETRIC_SIMT_BIG_SIZE_BRANCH 22001

// #define CIRCULAR_SIMT_BRANCH 24000
// #define CIRCULAR_SIMT_BIG_SIZE_BRANCH 24001

// template <typename T, int32_t KEY>
// __aicore__ inline void LaunchKernelPadGradMirrorSimt(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
// {
//     TPipe pipe;
//     GET_TILING_DATA_WITH_STRUCT(PadV3GradACTilingData, tilingData, tiling);
//     PadGradMirrorSimt<T, KEY> op;
//     op.Init(x, y, &tilingData);
//     op.Process(tiling);
// }

// extern "C" __global__ __aicore__ void pad_v3_grad(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
// {
//     KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
//     REGISTER_TILING_DEFAULT(PadV3GradACTilingData);
//     // if (TILING_KEY_IS(REFLECT_SIMT_BRANCH)){
//     //     LaunchKernelPadGradMirrorSimt<DTYPE_X, REFLECT_SIMT_BRANCH>(x, y, tiling);
//     // } 
//     // else if (TILING_KEY_IS(REFLECT_SIMT_BIG_SIZE_BRANCH)) {
//     //     LaunchKernelPadGradMirrorSimt<DTYPE_X, REFLECT_SIMT_BIG_SIZE_BRANCH>(x, y, tiling);
//     // } else if (TILING_KEY_IS(SYMMETRIC_SIMT_BRANCH)) {
//     //     LaunchKernelPadGradMirrorSimt<DTYPE_X, SYMMETRIC_SIMT_BRANCH>(x, y, tiling);
//     // } else if (TILING_KEY_IS(SYMMETRIC_SIMT_BIG_SIZE_BRANCH)) {
//     //     LaunchKernelPadGradMirrorSimt<DTYPE_X, SYMMETRIC_SIMT_BIG_SIZE_BRANCH>(x, y, tiling);
//     // }


// }