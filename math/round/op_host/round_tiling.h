
#ifndef TANH_TILING_H
#define TANH_TILING_H
#include "register/tilingdata_base.h"

struct TilingData {
  uint32_t smallCoreDataNum; // 小核处理的总数据量大小
  uint32_t bigCoreDataNum; // 大核处理的总数据量大小
  uint32_t finalBigTileNum; // 大核上数据搬运次数
  uint32_t finalSmallTileNum; // 小核上数据搬运次数
  uint32_t tileDataNum; // 单核单次可处理的数据量大小
  uint32_t smallTailDataNum; // 小核最后一次搬运处理的数据量大小
  uint32_t bigTailDataNum; // 大核最后一次搬运处理数据量大小
}
