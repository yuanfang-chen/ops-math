
#ifndef TANH_TILING_H
#define TANH_TILING_H
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(RoundTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, smallCoreDataNum); // 小核处理的总数据量大小
  TILING_DATA_FIELD_DEF(uint32_t, bigCoreDataNum); // 大核处理的总数据量大小
  TILING_DATA_FIELD_DEF(uint32_t, finalBigTileNum); // 大核上数据搬运次数
  TILING_DATA_FIELD_DEF(uint32_t, finalSmallTileNum); // 小核上数据搬运次数
  TILING_DATA_FIELD_DEF(uint32_t, tileDataNum); // 单核单次可处理的数据量大小
  TILING_DATA_FIELD_DEF(uint32_t, smallTailDataNum); // 小核最后一次搬运处理的数据量大小
  TILING_DATA_FIELD_DEF(uint32_t, bigTailDataNum); // 大核最后一次搬运处理数据量大小
  TILING_DATA_FIELD_DEF(uint32_t, tailBlockNum); // 大核个数
  TILING_DATA_FIELD_DEF(int64_t, decimals);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(Round, RoundTilingData)
} // namespace optiling
#endif // TANH_TILING_H
