/**
<<<<<<< HEAD
<<<<<<< HEAD
<<<<<<< HEAD
<<<<<<< HEAD
=======
>>>>>>> cd13c8133 ([add][normal]1.更新copyright；2.解决codecheck问题)
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
=======
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
>>>>>>> d15b6c495 (feat(math/rsqrt): 新增Rsqrt算子API实现及文档)
=======
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
>>>>>>> 38b00fb0e4f7f9a4ee2d2728a59f6857de7af2bc
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
<<<<<<< HEAD
<<<<<<< HEAD
=======
 * This program is free software, you can redistribute it and/or modify it.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
>>>>>>> 43bc66545 ([add][normal]1.提交Ascend C实现的Rsqrt算子)
=======
>>>>>>> cd13c8133 ([add][normal]1.更新copyright；2.解决codecheck问题)
=======
>>>>>>> 38b00fb0e4f7f9a4ee2d2728a59f6857de7af2bc

/*!
 * \file rsqrt_tiling_key.h
 * \brief rsqrt tiling key declare
 */

#ifndef __RSQRT_TILING_KEY_H__
#define __RSQRT_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

/* Mode场景定义 */
#define ELEMENTWISE_TPL_SCH_MODE_0 0
#define ELEMENTWISE_TPL_SCH_MODE_1 1
/* 继续定义其他Mode场景... */

/* 模板参数 */
ASCENDC_TPL_ARGS_DECL(
    Rsqrt,
    ASCENDC_TPL_UINT_DECL(schMode, 1, ASCENDC_TPL_UI_LIST, ELEMENTWISE_TPL_SCH_MODE_0, ELEMENTWISE_TPL_SCH_MODE_1));

/* 模板参数组合 */
ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(schMode, ASCENDC_TPL_UI_LIST, ELEMENTWISE_TPL_SCH_MODE_0, ELEMENTWISE_TPL_SCH_MODE_1)));

<<<<<<< HEAD
#endif
=======
#endif
>>>>>>> 38b00fb0e4f7f9a4ee2d2728a59f6857de7af2bc
