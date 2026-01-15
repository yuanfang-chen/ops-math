#ifndef LP_LOSS_TILING_DEF_H
#define LP_LOSS_TILING_DEF_H
#include "register/tilingdata_base.h"

namespace optiling {
struct LpLossCompileInfo {
    int32_t totalCoreNum = 0;
    int64_t ubSize = 0;
    bool isRegbase = false;
};
} 
#endif