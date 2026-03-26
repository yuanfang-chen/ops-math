#include "split_v_tiling_strategy.h"

namespace optiling {
SplitVRuntimeInfo BuildRuntimeInfo(const SplitVParams& params, gert::TilingContext* context)
{
  SplitVRuntimeInfo info{};
  info.coreNum = params.coreNum;
  info.totalLength = 1;
  const int64_t rank = static_cast<int64_t>(params.xShape.GetDimNum());
  for (int64_t i = 0; i < rank; ++i) {
    const int64_t dim = params.xShape.GetDim(static_cast<size_t>(i));
    if (dim < 0) {
      for (size_t j = 0; j < params.sizeSplits.size(); ++j) {
        info.totalLength *= params.sizeSplits[j];
      }
    } else if (dim > 0) {
      info.totalLength *= static_cast<uint64_t>(dim);
    }
  }
  info.dataSize = ge::GetSizeByDataType(params.dtype);
  info.alignNum = kBlockSize / info.dataSize;

  auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
  uint64_t ubNum = 0;
  ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubNum);
    printf("ubNum:%lu\n", ubNum);
  ubNum -= kReserveSize;
  ubNum /= info.dataSize;

  info.maxTileLength = ubNum / (kDoubleBuffer * kQueueNum) / info.alignNum * info.alignNum;
  return info;
}

std::vector<uint64_t> BuildSplitSizeBuffer(const std::vector<uint64_t>& sizeSplits)
{
  std::vector<uint64_t> splitSizes(kMaxSplitNum, 0);
  size_t splitCount = std::min(sizeSplits.size(), splitSizes.size());
  for (size_t i = 0; i < splitCount; ++i) {
    splitSizes[i] = sizeSplits[i];
  }
  return splitSizes;
}

}  // namespace optiling
