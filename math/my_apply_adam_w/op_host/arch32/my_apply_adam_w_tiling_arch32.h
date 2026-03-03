/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of the
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. Do not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file my_apply_adam_w_tiling_arch32.h
 * \brief MyApplyAdamW tiling header for arch32 (Ascend910B A2 architecture)
 */

#ifndef MY_APPLY_ADAM_W_TILING_ARCH32_H
#define MY_APPLY_ADAM_W_TILING_ARCH32_H

#include "register/op_impl_registry.h"

namespace optiling {

// 编译信息结构体 - arch32架构专用
struct MyApplyAdamWCompileInfoArch32 {
    int64_t totalCoreNum = 24;   // Ascend910B 最大核数
    int64_t ubSize = 128 * 1024; // 128KB UB
    bool isRegbase = false;      // 是否为regbase模式
};

} // namespace optiling

#endif // MY_APPLY_ADAM_W_TILING_ARCH32_H