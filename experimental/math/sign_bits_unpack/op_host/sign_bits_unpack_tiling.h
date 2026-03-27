#ifndef SIGN_BITS_UNPACK_TILING_H
#define SIGN_BITS_UNPACK_TILING_H

#include <cstdint>

namespace optiling {

enum class DtypeTilingKey : int32_t {
    kFloat16 = 0,
    kFloat32 = 1
};

struct SignBitsUnpackTilingData {
    int64_t totalLength;
    int64_t tileBlockNum;
    int64_t tileDataNum;
    int64_t finalSmallTileNum;
    int64_t finalBigTileNum;
    int64_t coreNum;
    int64_t tilingKey;
    bool hasTail;
    int64_t tailDataNum;
};

}

#endif
