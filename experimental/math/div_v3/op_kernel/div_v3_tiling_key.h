/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 */

/*!
 * \file div_v3_tiling_key.h
 * \brief DivV3 tiling key declaration
 */

#ifndef __DIV_V3_TILING_KEY_H__
#define __DIV_V3_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

#define ELEMENTWISE_TPL_SCH_MODE_0 0
#define ELEMENTWISE_TPL_SCH_MODE_1 1

ASCENDC_TPL_ARGS_DECL(DivV3,
    ASCENDC_TPL_UINT_DECL(schMode, 1,
    ASCENDC_TPL_UI_LIST,
    ELEMENTWISE_TPL_SCH_MODE_0,
    ELEMENTWISE_TPL_SCH_MODE_1),);

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(schMode,
    ASCENDC_TPL_UI_LIST,
    ELEMENTWISE_TPL_SCH_MODE_0,
    ELEMENTWISE_TPL_SCH_MODE_1)),);

#endif // __DIV_V3_TILING_KEY_H__
