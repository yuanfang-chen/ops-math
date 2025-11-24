#ifndef TILE_CUSTOM_TILING_H_
#define TILE_CUSTOM_TILING_H_

#include "register/tilingdata_base.h"

namespace optiling
{
BEGIN_TILING_DATA_DEF(TileCustomTilingData)

    TILING_DATA_FIELD_DEF(uint32_t, totalIn);
    TILING_DATA_FIELD_DEF(uint32_t, totalOut);

    TILING_DATA_FIELD_DEF(uint32_t, tileNum);

    TILING_DATA_FIELD_DEF(uint32_t, n);
    TILING_DATA_FIELD_DEF(uint32_t, c);
    TILING_DATA_FIELD_DEF(uint32_t, h);
    TILING_DATA_FIELD_DEF(uint32_t, w);

    TILING_DATA_FIELD_DEF(uint32_t, mN);
    TILING_DATA_FIELD_DEF(uint32_t, mC);
    TILING_DATA_FIELD_DEF(uint32_t, mH);
    TILING_DATA_FIELD_DEF(uint32_t, mW);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(TileCustom, TileCustomTilingData)
} // namespace optiling

#endif // TILE_CUSTOM_TILING_H_
