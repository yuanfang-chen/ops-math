/**
 * \file log_add_exp_tiling_key.h
 * \brief TilingKey definition for LogAddExp operator
 *
 * TilingKey mapping:
 * - LOG_ADD_EXP_TPL_SCH_MODE_FP32 (0): float32 native precision
 * - LOG_ADD_EXP_TPL_SCH_MODE_FP16 (1): float16 input, promoted to fp32 internally
 * - LOG_ADD_EXP_TPL_SCH_MODE_BF16 (2): bfloat16 input, promoted to fp32 internally
 */

#ifndef __LOG_ADD_EXP_TILING_KEY_H__
#define __LOG_ADD_EXP_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

#define LOG_ADD_EXP_TPL_SCH_MODE_FP32 0
#define LOG_ADD_EXP_TPL_SCH_MODE_FP16 1
#define LOG_ADD_EXP_TPL_SCH_MODE_BF16 2

ASCENDC_TPL_ARGS_DECL(
    LogAddExp,
    ASCENDC_TPL_UINT_DECL(schMode, 2, ASCENDC_TPL_UI_LIST,
                          LOG_ADD_EXP_TPL_SCH_MODE_FP32,
                          LOG_ADD_EXP_TPL_SCH_MODE_FP16,
                          LOG_ADD_EXP_TPL_SCH_MODE_BF16));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(schMode, ASCENDC_TPL_UI_LIST,
                         LOG_ADD_EXP_TPL_SCH_MODE_FP32,
                         LOG_ADD_EXP_TPL_SCH_MODE_FP16,
                         LOG_ADD_EXP_TPL_SCH_MODE_BF16)));

#endif
