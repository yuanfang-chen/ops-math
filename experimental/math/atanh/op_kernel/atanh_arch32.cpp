/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * CANN Open Software License Agreement Version 2.0
 */

/*!
 * \file atanh_arch32.cpp
 * \brief Atanh 算子 kernel 入口（arch32 架构）
 */

#include "arch32/atanh.h"

template <typename D_T_X, int BUFFER_MODE>
__global__ __aicore__ void atanh(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(AtanhTilingData);
    GET_TILING_DATA_WITH_STRUCT(AtanhTilingData, tilingData, tiling);
    NsAtanh::Atanh<D_T_X, BUFFER_MODE> op;
    op.Init(x, y, &tilingData);
    op.Process();
}
