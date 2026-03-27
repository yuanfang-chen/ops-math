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
 * \file asin_v3_tiling_key.h
 * \brief TilingKey definitions for asin_v3 operator
 */

#ifndef ASIN_V3_TILING_KEY_H
#define ASIN_V3_TILING_KEY_H

namespace AsinV3Ns {

// TilingKey definitions
constexpr uint64_t ASIN_V3_TILING_KEY_FP16 = 101;
constexpr uint64_t ASIN_V3_TILING_KEY_FP32 = 102;
constexpr uint64_t ASIN_V3_TILING_KEY_BF16 = 103;
constexpr uint64_t ASIN_V3_TILING_KEY_DOUBLE = 104;

}  // namespace AsinV3Ns

#endif  // ASIN_V3_TILING_KEY_H
