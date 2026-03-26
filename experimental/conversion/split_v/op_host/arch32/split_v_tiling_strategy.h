#pragma once

#include "../../op_kernel/split_v_tiling_data.h"
#include "register/op_def_registry.h"
#include "tiling/transpose/confusion_transpose_tiling.h"
#include "tiling/platform/platform_ascendc.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace optiling {
constexpr uint64_t kDoubleBuffer = 2;
constexpr uint64_t kBlockSize = 32;
constexpr uint64_t kReserveSize = 8 * 1024;
constexpr uint64_t kQueueNum = 2;
constexpr uint64_t kGapRestraint = 65536;
constexpr uint64_t kBlockCountRestraint = 4095;
constexpr uint64_t kBlockLenRestraint = 65535;
constexpr size_t kMaxSplitNum = 61;
constexpr uint64_t kTransSize= 16 * 16;

struct SplitVParams {
  gert::TilingContext* context;
  gert::Shape xShape;
  int64_t splitDim;
  uint64_t outerLength = 1;
  uint64_t innerLength = 1;
  std::vector<uint64_t> sizeSplits;
  ge::DataType dtype;
  uint64_t coreNum;
};

struct SplitVStrategy {
  const char* name;
  bool (*Match)(const SplitVParams&);
  ge::graphStatus (*DoTiling)(const SplitVParams&, SplitVTilingData*, gert::TilingContext*);
};

struct SplitVRuntimeInfo {
  uint64_t coreNum = 1;
  uint64_t totalLength = 0;
  uint64_t dataSize = 0;
  uint64_t alignNum = 1;
  uint64_t maxTileLength = 0;
};

SplitVParams ParseParams(gert::TilingContext* context);
ge::graphStatus DispatchSplitVStrategies(gert::TilingContext* context);
SplitVRuntimeInfo BuildRuntimeInfo(const SplitVParams& params, gert::TilingContext* context);
std::vector<uint64_t> BuildSplitSizeBuffer(const std::vector<uint64_t>& sizeSplits);

template <typename T>
inline void ComputeTileLoopInfo(T length, T tileLength, T& tileLoopNum, T& lastTileLength)
{
  tileLoopNum = (length + tileLength - 1) / tileLength;
  lastTileLength = length - (tileLoopNum - 1) * tileLength;
}

template <typename T>
inline void CopyTilingArr(T* dst, const T* src, size_t num)
{
  for (size_t i = 0; i < num; ++i) {
    dst[i] = src[i];
  }
}

SplitVStrategy GetSplitVStrategyMode1();
SplitVStrategy GetSplitVStrategyMode2();
SplitVStrategy GetSplitVStrategyMode3();
SplitVStrategy GetSplitVStrategyMode4();
SplitVStrategy GetSplitVStrategyMode5();
SplitVStrategy GetSplitVStrategyMode6();


}  // namespace optiling
