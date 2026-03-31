/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2025 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 *
 * This program is free software: you can redistribute it and/or modify it.
 * Licensed under the CANN Open Software License Agreement Version 2.0 (the "License").
 * You may not use this file except in compliance with the License.
 * See the LICENSE file at the root of the repository for the full text of the License.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTIES OF ANY KIND, EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*!
 * \file sign_bits_unpack.cpp
 * \brief
*/

#include "sign_bits_unpack.h"

enum class SignBitsUnpackTilingKey : uint32_t
{
    TILING_KEY_SIGN_BITS_UNPACK_HALF = 0,
    TILING_KEY_SIGN_BITS_UNPACK_FLOAT = 1,
};

template <uint32_t schMode>
__global__ __aicore__ void sign_bits_unpack(GM_ADDR input, GM_ADDR output, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(SignBitsUnpackTilingData);
    GET_TILING_DATA_WITH_STRUCT(SignBitsUnpackTilingData, tilingData, tiling);
    if constexpr (schMode == static_cast<uint32_t>(SignBitsUnpackTilingKey::TILING_KEY_SIGN_BITS_UNPACK_HALF)) {
        NsSignBitsUnpack::SignBitsUnpack<half> op;
        op.Init(input, output, &tilingData);
        op.Process();
    }
    else if constexpr (schMode == static_cast<uint32_t>(SignBitsUnpackTilingKey::TILING_KEY_SIGN_BITS_UNPACK_FLOAT)) {
        NsSignBitsUnpack::SignBitsUnpack<float> op;
        op.Init(input, output, &tilingData);
        op.Process();
    }
}
