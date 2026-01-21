#ifndef LP_LOSS_TILING_DATA_H
#define LP_LOSS_TILING_DATA_H

#include <cstdint>

struct LpLossTilingData {
    uint64_t totalNum;
    uint64_t coreNum;
    uint64_t smallCoreDataNum;
    uint64_t bigCoreDataNum;
    uint64_t finalBigTileNum;
    uint64_t finalSmallTileNum;
    uint64_t tileDataNum;
    uint64_t smallTailDataNum;
    uint64_t bigTailDataNum;
    uint64_t tailBlockNum;
    uint32_t reduction; // [新增] 0: none, 1: mean, 2: sum
};

#endif