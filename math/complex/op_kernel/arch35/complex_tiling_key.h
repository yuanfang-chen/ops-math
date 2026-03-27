/*!
 * \file complex_tiling_key.h
 * \brief Complex operator TilingKey template parameter definition
 *
 * Template parameters:
 *   - D_T: Data type (C_DT_FLOAT, C_DT_FLOAT16) mapped from input(0)
 *   - BROADCAST_MODE: Broadcast mode (0=no broadcast/same shape, 1=needs broadcast)
 */

#ifndef __COMPLEX_TILING_KEY_H__
#define __COMPLEX_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

ASCENDC_TPL_ARGS_DECL(Complex,
    ASCENDC_TPL_DATATYPE_DECL(D_T, C_DT_FLOAT, C_DT_FLOAT16, ASCENDC_TPL_INPUT(0)),
    ASCENDC_TPL_UINT_DECL(BROADCAST_MODE, 8, ASCENDC_TPL_UI_LIST, 0, 1)
);

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(D_T, C_DT_FLOAT),
        ASCENDC_TPL_UINT_SEL(BROADCAST_MODE, ASCENDC_TPL_UI_LIST, 0, 1)
    ),
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(D_T, C_DT_FLOAT16),
        ASCENDC_TPL_UINT_SEL(BROADCAST_MODE, ASCENDC_TPL_UI_LIST, 0, 1)
    ),
);

#endif // __COMPLEX_TILING_KEY_H__
