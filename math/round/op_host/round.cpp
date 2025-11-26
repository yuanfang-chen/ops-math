
#include "round_tiling.h"
#include "register/op_def_registry.h"
#include "graph/utils/type_utils.h"
#include "tiling/platform/platform_ascendc.h"
#include <iostream>
#include <cmath>


namespace optiling {
    const uint32_t BLOCK_SIZE = 32; // 固定值，数据搬运和数据计算的最小单位为block，每个block32个字节
    const uint32_t BUFFER_NUM = 2; // 做double buffer，计算优化tips
static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
