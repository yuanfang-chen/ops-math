#include "split_v_tiling_strategy.h"

namespace {
bool MatchMode6(const optiling::SplitVParams& params)
{
  const uint64_t splitNum = params.sizeSplits.size();
  if (splitNum <= 1 || splitNum > 16 || params.innerLength != 1 || params.outerLength < optiling::kTransSize ||
      ge::GetSizeByDataType(params.dtype) != sizeof(int16_t)) {
    return false;
  }

  for (size_t i = 0; i < splitNum; ++i) {
    if (params.sizeSplits[i] != 1) {
      return false;
    }
  }
  return true;
}

ge::graphStatus DoTilingMode6(const optiling::SplitVParams& params, SplitVTilingData* tiling,
                              gert::TilingContext* context)
{
  constexpr uint32_t kTransposeType = 7;
  const std::vector<int64_t> shapeVec = {16, 16};
  const ge::Shape srcShape(shapeVec);

  uint32_t maxValue = 0;
  uint32_t minValue = 0;
  AscendC::GetTransposeMaxMinTmpSize(srcShape, sizeof(int16_t), kTransposeType, maxValue, minValue);
  const uint32_t stackBufferSize = minValue;
  AscendC::GetTransposeTilingInfo(srcShape, stackBufferSize, sizeof(int16_t), kTransposeType,
                                  tiling->confusionTransposeTilingData);

  const auto runtime = optiling::BuildRuntimeInfo(params, context);
  const uint64_t splitNum = params.sizeSplits.size();
  const uint64_t outerLength = params.outerLength;
  const uint64_t ubCapacityBytes =
      runtime.maxTileLength * ge::GetSizeByDataType(params.dtype) * optiling::kDoubleBuffer * optiling::kQueueNum;
  const uint64_t bytesPerSeg =
      optiling::kTransSize * ge::GetSizeByDataType(params.dtype) * (2 * splitNum + 2);

  if (ubCapacityBytes <= stackBufferSize || bytesPerSeg == 0) {
    return ge::GRAPH_FAILED;
  }

  const uint64_t maxSeg = (ubCapacityBytes - stackBufferSize) / bytesPerSeg;
  if (maxSeg == 0) {
    return ge::GRAPH_FAILED;
  }

  const uint64_t totalSeg = outerLength / optiling::kTransSize;
  const uint64_t fullBatchNum = totalSeg / maxSeg;
  const uint64_t needCore = std::min(runtime.coreNum, std::max<uint64_t>(fullBatchNum, 1));
  uint64_t formerAssignmentNum = fullBatchNum / needCore;
  const uint64_t tailAssignmentNum = formerAssignmentNum;
  const uint64_t tailNum = fullBatchNum % needCore;
  if (tailNum > 0) {
    formerAssignmentNum += 1;
  }

  tiling->splitNum = static_cast<uint32_t>(splitNum);
  tiling->totalLength = runtime.totalLength;
  tiling->innerLength = params.innerLength;
  tiling->outerLength = outerLength;
  tiling->totalInnerLength = splitNum;
  tiling->needCoreNum = needCore;
  tiling->maxSeg = maxSeg;
  tiling->formerAssignmentNum = formerAssignmentNum;
  tiling->tailAssignmentNum2 = tailAssignmentNum;
  tiling->lastCoreLastSegCount = totalSeg % maxSeg;
  tiling->lastCorelastRowCount = outerLength % optiling::kTransSize;
  tiling->tileLength = static_cast<uint32_t>(maxSeg * optiling::kTransSize * splitNum);
  tiling->shareBufferLength = stackBufferSize;
  tiling->outerTail = tailNum;

  context->SetBlockDim(needCore);
  context->SetTilingKey(6);
  return ge::GRAPH_SUCCESS;
}
}  // namespace

optiling::SplitVStrategy optiling::GetSplitVStrategyMode6()
{
  return {"mode6", MatchMode6, DoTilingMode6};
}
