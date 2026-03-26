#include "split_v_tiling_strategy.h"

namespace {
int64_t NormalizeSplitDim(int64_t splitDim, int64_t rank)
{
  if (rank <= 0) {
    return 0;
  }
  if (splitDim < 0) {
    splitDim += rank;
  }
  if (splitDim < 0) {
    splitDim = 0;
  }
  if (splitDim >= rank) {
    splitDim = rank - 1;
  }
  return splitDim;
}

bool GetTensorScalarInt64(const gert::Tensor* tensor, int64_t& value)
{
  if (tensor == nullptr) {
    return false;
  }
  if (tensor->GetDataType() == ge::DataType::DT_INT32) {
    const int32_t* data = tensor->GetData<int32_t>();
    if (data == nullptr) {
      return false;
    }
    value = static_cast<int64_t>(*data);
    return true;
  }
  if (tensor->GetDataType() == ge::DataType::DT_INT64) {
    const int64_t* data = tensor->GetData<int64_t>();
    if (data == nullptr) {
      return false;
    }
    value = *data;
    return true;
  }
  return false;
}

uint64_t ComputeDimProduct(const gert::Shape& shape, const std::vector<uint64_t>& sizeSplits, int64_t begin, int64_t end)
{
  uint64_t product = 1;
  for (int64_t i = begin; i < end; ++i) {
    const int64_t dim = shape.GetDim(static_cast<size_t>(i));
    if (dim < 0) {
      for (size_t j = 0; j < sizeSplits.size(); ++j) {
        product *= sizeSplits[j];
      }
    } else if (dim > 0) {
      product *= static_cast<uint64_t>(dim);
    }
  }
  return product;
}

std::vector<uint64_t> ParseSizeSplits(gert::TilingContext* context)
{
  const gert::StorageShape* xShapeStorage = context->GetInputShape(0);
  if (xShapeStorage == nullptr) {
    return {};
  }
  const auto xShape = xShapeStorage->GetOriginShape();
  const int64_t rank = static_cast<int64_t>(xShape.GetDimNum());

  const auto splitDimTensor = context->GetInputTensor(2);
  int64_t splitDim = 0;
  if (!GetTensorScalarInt64(splitDimTensor, splitDim)) {
    return {};
  }
  splitDim = NormalizeSplitDim(splitDim, rank);

  const gert::Tensor* sizeSplitsTensor = context->GetInputTensor(1);
  if (sizeSplitsTensor == nullptr) {
    return {};
  }
  std::vector<uint64_t> sizeSplits;
  uint64_t totalSplitLength = 0;
  int32_t negativeSizeIndex = -1;
  if(sizeSplitsTensor->GetDataType() == ge::DataType::DT_INT32) {
    const int32_t* data = sizeSplitsTensor->GetData<int32_t>();
    if (data == nullptr) {
      return {};
    }
    size_t size = sizeSplitsTensor->GetShapeSize();
    sizeSplits.reserve(size);
    for (size_t i = 0; i < size; ++i) {
      if (data[i] < 0) {
        sizeSplits.push_back(0);
        negativeSizeIndex = static_cast<int32_t>(i);
        continue;
      }
      totalSplitLength += static_cast<uint64_t>(data[i]);
      sizeSplits.push_back(static_cast<uint64_t>(data[i]));
    }
  } else if(sizeSplitsTensor->GetDataType() == ge::DataType::DT_INT64) {
    const int64_t* data = sizeSplitsTensor->GetData<int64_t>();
    if (data == nullptr) {
      return {};
    }
    size_t size = sizeSplitsTensor->GetShapeSize();
    sizeSplits.reserve(size);
    for (size_t i = 0; i < size; ++i) {
      if (data[i] < 0) {
        sizeSplits.push_back(0);
        negativeSizeIndex = static_cast<int32_t>(i);
        continue;
      }
      totalSplitLength += static_cast<uint64_t>(data[i]);
      sizeSplits.push_back(static_cast<uint64_t>(data[i]));
    }
  } else {
    return {};
  }
  if(negativeSizeIndex != -1 && rank > 0) {
    const int64_t dimValue = xShape.GetDim(static_cast<size_t>(splitDim));
    if (dimValue > 0 && static_cast<uint64_t>(dimValue) >= totalSplitLength) {
      sizeSplits[static_cast<size_t>(negativeSizeIndex)] = static_cast<uint64_t>(dimValue) - totalSplitLength;
    }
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
  const int64_t rank = static_cast<int64_t>(params.xShape.GetDimNum());

  const auto splitDimTensor = context->GetInputTensor(2);
  int64_t splitDim = 0;
  if (GetTensorScalarInt64(splitDimTensor, splitDim)) {
    params.splitDim = NormalizeSplitDim(splitDim, rank);
  } else {
    params.splitDim = 0;
  }

  params.sizeSplits = ParseSizeSplits(context);
  params.outerLength = ComputeDimProduct(params.xShape, params.sizeSplits, 0, params.splitDim);
  params.innerLength = ComputeDimProduct(params.xShape, params.sizeSplits, params.splitDim + 1, rank);
  return params;
}

ge::graphStatus DispatchSplitVStrategies(gert::TilingContext* context)
{
  SplitVParams params = ParseParams(context);
  if (params.sizeSplits.empty()) {
    return ge::GRAPH_FAILED;
  }
  SplitVTilingData *tiling = context->GetTilingData<SplitVTilingData>();

  SplitVStrategy strategies[] = {
      GetSplitVStrategyMode1(),
      GetSplitVStrategyMode5(),
      GetSplitVStrategyMode2(),
      GetSplitVStrategyMode6(),
      GetSplitVStrategyMode4(),
      GetSplitVStrategyMode3()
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

