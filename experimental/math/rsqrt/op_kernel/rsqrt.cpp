/**
<<<<<<< HEAD
<<<<<<< HEAD
<<<<<<< HEAD
<<<<<<< HEAD
=======
>>>>>>> cd13c8133 ([add][normal]1.更新copyright；2.解决codecheck问题)
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
=======
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
>>>>>>> d15b6c495 (feat(math/rsqrt): 新增Rsqrt算子API实现及文档)
=======
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
>>>>>>> 38b00fb0e4f7f9a4ee2d2728a59f6857de7af2bc
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
<<<<<<< HEAD
<<<<<<< HEAD
=======
 * This program is free software, you can redistribute it and/or modify it.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
>>>>>>> 43bc66545 ([add][normal]1.提交Ascend C实现的Rsqrt算子)
=======
>>>>>>> cd13c8133 ([add][normal]1.更新copyright；2.解决codecheck问题)
=======
>>>>>>> 38b00fb0e4f7f9a4ee2d2728a59f6857de7af2bc

/*!
 * \file rsqrt.cpp
 * \brief
 */

#include "rsqrt.h"

using namespace NsRsqrt;

template <uint32_t schMode>
__global__ __aicore__ void rsqrt(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(RsqrtTilingData);
    GET_TILING_DATA_WITH_STRUCT(RsqrtTilingData, tiling_data, tiling);

    KernelRsqrt<DTYPE_X>  op;
    op.Init(x, y,tiling_data.smallCoreDataNum, 
        tiling_data.bigCoreDataNum, tiling_data.finalBigTileNum, 
        tiling_data.finalSmallTileNum, tiling_data.tileDataNum, 
        tiling_data.smallTailDataNum, tiling_data.bigTailDataNum, 
        tiling_data.tailBlockNum);  
    op.Process();
}

#ifndef ASCENDC_CPU_DEBUG
// call of kernel function
void rsqrt_do(uint32_t blockDim, void *l2ctrl, void *stream, uint8_t *x, uint8_t *y,
                   uint8_t *workspace, uint8_t *tiling)
{
    rsqrt<<<blockDim, l2ctrl, stream>>>(x, y, workspace, tiling);
}
#endif
