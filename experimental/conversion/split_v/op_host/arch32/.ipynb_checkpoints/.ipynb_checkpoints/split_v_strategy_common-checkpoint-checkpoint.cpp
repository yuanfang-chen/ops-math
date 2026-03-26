#include "split_v_strategy.h"

namespace optiling {
SplitVRuntimeInfo BuildRuntimeInfo(const SplitVParams& params, gert::TilingContext* context)
{
  SplitVRuntimeInfo info{};
  info.coreNum = params.coreNum;
  info.totalLength = params.outerLength * params.innerLength;
  for(const auto& sizeSplit : params.sizeSplits){
    info.totalLength *= sizeSplit;
  }
  info.dataSize = ge::GetSizeByDataType(params.dtype);
  info.alignNum = kBlockSize / info.dataSize;

  auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
  uint64_t ubNum = 0;
  ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubNum);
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

template<typename T>
void CopyTilingArr(T* dst, const T* src, size_t num){
    for(size_t i = 0; i < num; i++) {
        dst[i] = src[i];
    }
}

}  // namespace optiling
