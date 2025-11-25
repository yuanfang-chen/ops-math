/**
 * FloorDiv tiling key definition (same style as add_example).
 */
#ifndef FLOOR_DIV_TILING_KEY_H
#define FLOOR_DIV_TILING_KEY_H

#include "ascendc/host_api/tiling/template_argument.h"

namespace optiling {

// 和 add_example 一样，用一个无符号整型的模板参数 schMode 来区分不同分支
#define FLOORDIV_TPL_SCH_MODE_FP16  0
#define FLOORDIV_TPL_SCH_MODE_FP32  1
#define FLOORDIV_TPL_SCH_MODE_BF16  2
#define FLOORDIV_TPL_SCH_MODE_INT32 3

// 声明 FloorDiv 的模板参数列表
ASCENDC_TPL_ARGS_DECL(FloorDiv,
    ASCENDC_TPL_UINT_DECL(schMode, 1, ASCENDC_TPL_UI_LIST,
        FLOORDIV_TPL_SCH_MODE_FP16,
        FLOORDIV_TPL_SCH_MODE_FP32,
        FLOORDIV_TPL_SCH_MODE_BF16,
        FLOORDIV_TPL_SCH_MODE_INT32));

// 注册模板 key，供 GET_TPL_TILING_KEY(...) 使用
ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_UINT_SEL(schMode, ASCENDC_TPL_UI_LIST,
            FLOORDIV_TPL_SCH_MODE_FP16,
            FLOORDIV_TPL_SCH_MODE_FP32,
            FLOORDIV_TPL_SCH_MODE_BF16,
            FLOORDIV_TPL_SCH_MODE_INT32)));

} // namespace optiling

#endif // FLOOR_DIV_TILING_KEY_H
