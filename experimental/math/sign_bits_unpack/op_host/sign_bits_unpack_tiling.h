#ifndef SIGN_BITS_UNPACK_TILING_H
#define SIGN_BITS_UNPACK_TILING_H

#include &lt;cstdint&gt;

namespace optiling {

struct SignBitsUnpackTilingData {
    int64_t totalLength;
    int64_t tileBlockNum;
    int64_t tileDataNum;
    int64_t finalSmallTileNum;
    int64_t finalBigTileNum;
    int64_t coreNum;
    int64_t tilingKey;
};

}

#endif

