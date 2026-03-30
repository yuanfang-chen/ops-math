/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 */

/*!
 * \file div_v3.cpp
 * \brief DivV3 kernel entry point
 */

#include "div_v3.h"

template <uint32_t schMode>
__global__ __aicore__ void div_v3(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(DivV3TilingData);
    GET_TILING_DATA_WITH_STRUCT(DivV3TilingData, tilingData, tiling);
    NsDivV3::DivV3<DTYPE_X1> op;
    op.Init(x, y, z, &tilingData);
    op.Process();
}
