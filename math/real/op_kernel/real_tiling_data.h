/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef REAL_TILING_DATA_H
#define REAL_TILING_DATA_H

#include "kernel_tiling/kernel_tiling.h"

namespace RealNs {
    struct RealTilingData {
        int64_t totalLength;
        int64_t tileLength;
        int64_t formerNum;
        int64_t tailNum;
        int64_t formerLength;
        int64_t tailLength;
    };
}

#endif // REAL_TILING_DATA_H
