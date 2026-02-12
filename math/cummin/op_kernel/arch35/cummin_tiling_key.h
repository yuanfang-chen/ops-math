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
 * \file cummin_regbase_tiling_key.h
 * \brief cummin_regbase_tiling_key.h declare 
 */

#ifndef CUMMIN_REGBASE_TILING_KEY_H
#define CUMMIN_REGBASE_TILING_KEY_H
#include "ascendc/host_api/tiling/template_argument.h"

#define CUMMIN_TILING 0


// 模板参数
ASCENDC_TPL_ARGS_DECL(Modulate,
    ASCENDC_TPL_UINT_DECL(tilingStrategy, ASCENDC_TPL_8_BW, ASCENDC_TPL_UI_LIST, \
                          CUMMIN_TILING, CUMMIN_TILING), // LIST模式, 穷举
);

// 模板参数组合
// 用于调用GET_TPL_TILING_KEY获取TilingKey时，接口内部校验TilingKey是否合法
ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_UINT_SEL(tilingStrategy, ASCENDC_TPL_UI_RANGE, 1, CUMMIN_TILING, CUMMIN_TILING)
    )
);

#endif // CUMMIN_REGBASE_TILING_KEY_H