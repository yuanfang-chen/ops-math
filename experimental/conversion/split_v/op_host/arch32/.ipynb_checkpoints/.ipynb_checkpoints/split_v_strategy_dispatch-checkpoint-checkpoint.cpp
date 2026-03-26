#include "split_v_strategy.h"

namespace {
uint64_t ComputeDimProduct(const gert::Shape& shape,const uint64_t *splitSize, uint64_t begin, uint64_t end, int64_t splitDim)
{
  int64_t totalSplitLength = 0;
  if(shape.GetDim(splitDim) < 0 && splitDim >= begin && splitDim < end){
    for(int i = 0; i < shape.GetDimNum(); i++){
      totalSplitLength += splitSize[i];
    }
  }
  uint64_t product = 1;
  for (uint64_t i = begin; i < end; ++i) {
    if(shape.GetDim(i) < 0){
      product *= totalSplitLength;
    } else {
      product *= shape.GetDim(i);
    }
  }
  return product;
}

std::vector<uint64_t> ParseSizeSplits(gert::TilingContext* context)
{
  const auto* sizeSplitList = context->GetAttrs()->GetListInt(0);
  const auto* data = sizeSplitList->GetData();
  const auto xShape = context->GetInputShape(0)->GetOriginShape();
  int64_t splitDim = *(context->GetAttrs()->GetInt(1));
  splitDim = (splitDim + xShape.GetDimNum()) % xShape.GetDimNum();


  int64_t totalSplitSize = 0;
  size_t size = sizeSplitList->GetSize();
  std::vector<uint64_t> sizeSplits;
  sizeSplits.reserve(size);
  int32_t index = -1;
  for (size_t i = 0; i < size; ++i) {
    sizeSplits.push_back(static_cast<uint64_t>(data[i]));
    if(data[i] < 0){
      index = i;
      continue;
    }
    totalSplitSize += data[i];
  }
  if (index != -1) {
    sizeSplits[index] = xShape.GetDim(splitDim) - totalSplitSize;
  }
  return sizeSplits;
}
}  // namespace

namespace optiling {
SplitVParams ParseParams(gert::TilingContext* context)
{
  SplitVParams params{};
  auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
  params.coreNum = ascendcPlatform.GetCoreNumAiv();
  params.context = context;
  params.xShape = context->GetInputShape(0)->GetOriginShape();
  params.dtype = context->GetInputDesc(0)->GetDataType();

  params.splitDim = *(context->GetAttrs()->GetInt(1));
  params.splitDim = (params.splitDim + params.xShape.GetDimNum()) % params.xShape.GetDimNum();
  params.sizeSplits = ParseSizeSplits(context);
  params.outerLength = ComputeDimProduct(params.xShape, params.sizeSplits.data(), 0, params.splitDim, params.splitDim);
  params.innerLength = ComputeDimProduct(params.xShape, params.sizeSplits.data(), params.splitDim + 1, params.xShape.GetDimNum(), params.splitDim);
  return params;
}

ge::graphStatus DispatchSplitVStrategies(gert::TilingContext* context)
{
  SplitVParams params = ParseParams(context);
  SplitVTilingData *tiling = context->GetTilingData<SplitVTilingData>();

  printf("params.splitDim: %lld\n", params.splitDim);
  printf("params.outerLength: %llu\n", params.outerLength);
  printf("params.innerLength: %llu\n", params.innerLength);

  SplitVStrategy strategies[] = {
      GetSplitVStrategyMode1(),
      GetSplitVStrategyMode5(),
      GetSplitVStrategyMode2(),
      GetSplitVStrategyMode4(),
      GetSplitVStrategyMode3(),
  };

  for (const auto& strategy : strategies) {
    if (strategy.Match == nullptr || !strategy.Match(params)) {
      continue;
    }

    ge::graphStatus ret = ge::GRAPH_FAILED;
    if (strategy.DoTiling != nullptr) {
      ret = strategy.DoTiling(params, tiling, context);
    }
    if (ret != ge::GRAPH_SUCCESS) {
      return ret;
    }
    return ge::GRAPH_SUCCESS;
  }
  return ge::GRAPH_FAILED;
}
}  // namespace optiling
