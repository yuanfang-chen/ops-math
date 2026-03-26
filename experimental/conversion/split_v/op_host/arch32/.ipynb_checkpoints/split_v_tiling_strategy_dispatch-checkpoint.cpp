#include "split_v_tiling_strategy.h"

namespace {
uint64_t ComputeDimProduct(const gert::Shape& shape, const std::vector<uint64_t>& sizeSplits, uint64_t begin, uint64_t end)
{
  uint64_t product = 1;
  for (uint64_t i = begin; i < end; ++i) {
    if(shape.GetDim(i) < 0) {
      for(size_t j = 0; j < sizeSplits.size(); ++j) {
        product *= sizeSplits[j];
      }
    } else if(shape.GetDim(i) > 0) {
      product *= shape.GetDim(i);
    }
    // product *= shape.GetDim(i);
  }
  return product;
}

std::vector<uint64_t> ParseSizeSplits(gert::TilingContext* context)
{
  const auto xShape = context->GetInputShape(0)->GetOriginShape();
  const auto splitDimTensor = context->GetInputTensor(2);
  int64_t splitDim = 0;
  if(splitDimTensor->GetDataType() == ge::DataType::DT_INT32) {
    splitDim = static_cast<int64_t>(*(splitDimTensor->GetData<int32_t>()));
  } else {
    splitDim = *(splitDimTensor->GetData<int64_t>());
  }
  splitDim = (splitDim + xShape.GetDimNum()) % xShape.GetDimNum();

  const gert::Tensor* sizeSplitsTensor = context->GetInputTensor(1);
  std::vector<uint64_t> sizeSplits;
  uint64_t totalSplitLength = 0;
  int32_t negativeSizeIndex = -1;
  if(sizeSplitsTensor->GetDataType() == ge::DataType::DT_INT32){
    const int32_t* data = sizeSplitsTensor->GetData<int32_t>();
    size_t size = sizeSplitsTensor->GetShapeSize();
    sizeSplits.reserve(size);
    for(size_t i = 0; i < size; ++i) {
      if(data[i] < 0) {
        sizeSplits.push_back(0);
        negativeSizeIndex = i;
        continue;
      }
      totalSplitLength += static_cast<uint64_t>(data[i]);
      sizeSplits.push_back(static_cast<uint64_t>(data[i]));
    }
  }else {
    const int64_t* data = sizeSplitsTensor->GetData<int64_t>();
    size_t size = sizeSplitsTensor->GetShapeSize();
    sizeSplits.reserve(size);
    for(size_t i = 0; i < size; ++i) {
      if(data[i] < 0) {
        sizeSplits.push_back(0);
        negativeSizeIndex = i;
        continue;
      }
      totalSplitLength += static_cast<uint64_t>(data[i]);
      sizeSplits.push_back(static_cast<uint64_t>(data[i]));
    }
  }
  if(negativeSizeIndex != -1) {
    sizeSplits[negativeSizeIndex] = static_cast<uint64_t>(xShape.GetDim(splitDim)) - totalSplitLength;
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

  const auto splitDimTensor = context->GetInputTensor(2);
  if(splitDimTensor->GetDataType() == ge::DataType::DT_INT32) {
    params.splitDim = static_cast<int64_t>(*(splitDimTensor->GetData<int32_t>()));
  } else {
    params.splitDim = *(splitDimTensor->GetData<int64_t>());
  }
  params.splitDim = (params.splitDim + params.xShape.GetDimNum()) % params.xShape.GetDimNum();
  params.sizeSplits = ParseSizeSplits(context);
  params.outerLength = ComputeDimProduct(params.xShape, params.sizeSplits, 0, params.splitDim);
  params.innerLength = ComputeDimProduct(params.xShape, params.sizeSplits, params.splitDim + 1, params.xShape.GetDimNum());
  return params;
}

ge::graphStatus DispatchSplitVStrategies(gert::TilingContext* context)
{
  SplitVParams params = ParseParams(context);
  SplitVTilingData *tiling = context->GetTilingData<SplitVTilingData>();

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
