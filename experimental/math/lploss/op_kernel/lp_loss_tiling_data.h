#ifndef LP_LOSS_TILING_DATA_H
#define LP_LOSS_TILING_DATA_H

#include <cstdint>

// 与 sqrt 算子的写法保持一致，使用纯 C++ 结构体描述 tiling 数据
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
};

#endif