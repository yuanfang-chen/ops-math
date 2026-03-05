/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to License for details. You may not use this file except in compliance with License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in root of software repository for full text of the License.
 * ---------------------------------------------------------------------------- */

#include "apply_adam_w_v2_proto.h"
#include "apply_adam_w_v2_tiling.h"

IMPL_OP(ApplyAdamWV2)
    .TilingFunc(TilingFunc)
    .BindTilingData(ApplyAdamWV2TilingData)
    .BindKernel("apply_adam_w_v2");
