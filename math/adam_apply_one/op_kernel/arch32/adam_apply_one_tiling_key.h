/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to License for details. You may not use this file except in compliance with License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file adam_apply_one_tiling_key.h
 * \brief adam_apply_one_tiling_key head file
 */

#ifndef ADAM_APPLY_ONE_TILING_KEY_H
#define ADAM_APPLY_ONE_TILING_KEY_H

#include <cstdint>

enum AdamApplyOneTilingKey {
    TILING_KEY_SMALL = 0,
    TILING_KEY_MEDIUM = 1,
    TILING_KEY_LARGE = 2,
    TILING_KEY_ALL_CORE = 3
};

struct AdamApplyOneTilingData {
    uint32_t totalLength;
    uint32_t usedCoreNum;
    uint32_t singleCoreLength;
    uint32_t tailLength;
    uint32_t dtypeSize;
    uint32_t tilingKey;
};

#endif // ADAM_APPLY_ONE_TILING_KEY_H
