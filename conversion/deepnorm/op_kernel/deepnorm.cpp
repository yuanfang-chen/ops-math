/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file deepnorm.cpp
 * \brief DeepNorm Kernel入口
 */

#include "arch32/deepnorm_tilingkey.h"
#include "arch32/deepnorm_kernel.h"

enum class DeepnormTilingKey : uint32_t
{
    TILING_KEY_AR_FULLLOAD = 0,
};

template <uint32_t TEMPLATE_MODE>
__global__ __aicore__ void deepnorm(
    GM_ADDR x, GM_ADDR gx, GM_ADDR gamma, GM_ADDR beta,
    GM_ADDR mean, GM_ADDR rstd, GM_ADDR y,
    GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(DeepnormTilingData);
    GET_TILING_DATA_WITH_STRUCT(DeepnormTilingData, tilingData, tiling);

    if constexpr (TEMPLATE_MODE == static_cast<uint32_t>(DeepnormTilingKey::TILING_KEY_AR_FULLLOAD)) {
        NsDeepnorm::Deepnorm<TEMPLATE_MODE> op;
        op.Init(x, gx, gamma, beta, mean, rstd, y, &tilingData);
        op.Process();
    }
}
