#ifndef TILE_CUSTOM_TILING_H
#define TILE_CUSTOM_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(TileTilingData)

  TILING_DATA_FIELD_DEF(uint32_t, in_n);
  TILING_DATA_FIELD_DEF(uint32_t, in_c);
  TILING_DATA_FIELD_DEF(uint32_t, in_h);
  TILING_DATA_FIELD_DEF(uint32_t, in_w);

  TILING_DATA_FIELD_DEF(uint32_t, out_n);
  TILING_DATA_FIELD_DEF(uint32_t, out_c);
  TILING_DATA_FIELD_DEF(uint32_t, out_h);
  TILING_DATA_FIELD_DEF(uint32_t, out_w);

  TILING_DATA_FIELD_DEF(uint32_t, mul_n);
  TILING_DATA_FIELD_DEF(uint32_t, mul_c);
  TILING_DATA_FIELD_DEF(uint32_t, mul_h);
  TILING_DATA_FIELD_DEF(uint32_t, mul_w);

  TILING_DATA_FIELD_DEF(uint64_t, totalLength);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(TileCustom, TileTilingData)

} // namespace optiling

#endif // TILE_CUSTOM_TILING_H



