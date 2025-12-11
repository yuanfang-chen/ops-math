/**
 * This program is free software, you can redistribute it and/or modify it.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file bitwise_and.cpp
 * \brief Kernel entry implementation of BitwiseAnd operator
*/

#include "bitwise_and.h"

// 定义BitwiseAnd Tiling Key，区分int16/uint16（无需转型）和int32（需ReinterpretCast转型）
enum class BitwiseAndTilingKey : uint32_t
{
    TILING_KEY_INT16_UINT16 = 0,  // int16/uint16类型（直接调用and算子）
    TILING_KEY_INT32 = 1,         // int32类型（需ReinterpretCast<int16>()后调用and算子）
};

// 通用Kernel核函数，适配不同调度模式和数据类型
template <uint32_t schMode>
__global__ __aicore__ void bitwise_and(GM_ADDR x, GM_ADDR y, GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling)
{
    // 注册并获取BitwiseAnd专属Tiling数据（与tiling层定义的结构体一致）
    REGISTER_TILING_DEFAULT(BitwiseAndTilingData);
    GET_TILING_DATA_WITH_STRUCT(BitwiseAndTilingData, tilingData, tiling);

    // 初始化BitwiseAnd Kernel实例（封装核心逻辑，定义在bitwise_and.h中）
    MyBitwiseAnd::KernelBitwiseAnd<DTYPE_X, DTYPE_OUT> op;
    
    // 初始化参数：输入x/y、输出out、tiling分块参数
    op.Init(
        x, y, out, tilingData.smallCoreDataNum, tilingData.bigCoreDataNum,
        tilingData.finalBigTileNum, tilingData.finalSmallTileNum, tilingData.tileDataNum,
        tilingData.smallTailDataNum, tilingData.bigTailDataNum, tilingData.tailBlockNum
    );
    
    // 执行核心逻辑（包含类型判断、ReinterpretCast转型、调用and算子）
    op.Process();
}
