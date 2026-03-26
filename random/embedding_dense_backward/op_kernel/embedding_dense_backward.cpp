/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file embedding_dense_backward.cpp
 * \brief embedding_dense_backward operator entry
 */

#include "arch35/embedding_dense_backward_simt.h"

enum class EmbeddingDenseBackwardTilingKey : uint32_t
{
    TILING_KEY_FP32 = 0,
    TILING_KEY_FP16 = 1,
};

template <uint32_t schMode>
__global__ __aicore__ void embedding_dense_backward(
    GM_ADDR grad,
    GM_ADDR indices,
    GM_ADDR grad_weight,
    GM_ADDR workspace,
    GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(EmbeddingDenseBackwardTilingData);
    GET_TILING_DATA_WITH_STRUCT(EmbeddingDenseBackwardTilingData, tilingData, tiling);

    if constexpr (schMode == static_cast<uint32_t>(EmbeddingDenseBackwardTilingKey::TILING_KEY_FP32)) {
        NsEmbeddingDenseBackward::Process<float>(grad, indices, grad_weight, &tilingData);
    }

    if constexpr (schMode == static_cast<uint32_t>(EmbeddingDenseBackwardTilingKey::TILING_KEY_FP16)) {
        NsEmbeddingDenseBackward::Process<half>(grad, indices, grad_weight, &tilingData);
    }
}
