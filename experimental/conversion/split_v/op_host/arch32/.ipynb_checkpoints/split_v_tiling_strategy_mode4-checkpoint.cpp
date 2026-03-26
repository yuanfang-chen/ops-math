#include "split_v_tiling_strategy.h"

namespace {
constexpr uint64_t kMaxRowElems = 48;

bool MatchMode4(const optiling::SplitVParams& params)
{
  if (params.sizeSplits.empty()) {
    return false;
  }
  if (ge::GetSizeByDataType(params.dtype) != 2) {
    return false;
  }

  uint64_t sum = 0;
  for (size_t i = 0; i + 1 < params.sizeSplits.size(); ++i) {
    sum += params.sizeSplits[i];
  }

  uint64_t lastElemNum = params.sizeSplits.back() * params.innerLength;
  if (sum * params.innerLength > optiling::kBlockSize / 2 || lastElemNum % (optiling::kBlockSize / 2) ||
      lastElemNum > kMaxRowElems) {
    return false;
  }
  if (params.outerLength < 16 * (optiling::kBlockSize / 2)) {
    return false;
  }
  return true;
}

ge::graphStatus DoTilingMode4(const optiling::SplitVParams& params, SplitVTilingData* tiling,
                              gert::TilingContext* context)
{
  const auto runtime = optiling::BuildRuntimeInfo(params, context);
  uint64_t totalInnerLength = runtime.totalLength / params.outerLength;
  uint64_t maxRowCount = 16 * runtime.alignNum;
  uint64_t fullBlocks = params.outerLength / maxRowCount;
  uint64_t tailRows = params.outerLength % maxRowCount;
  if (fullBlocks <= 0) {
    return ge::GRAPH_FAILED;
  }

  uint64_t needCore = std::min(runtime.coreNum, fullBlocks);
  uint64_t tileLoopNum = fullBlocks / needCore;
  uint64_t remBlocks = fullBlocks % needCore;
  uint64_t lastCoreTileLoopNum = tileLoopNum + remBlocks;
  lastCoreTileLoopNum = (tailRows == 0) ? lastCoreTileLoopNum : lastCoreTileLoopNum + 1;
  uint64_t formerCoreLength = tileLoopNum * maxRowCount;
  uint64_t tailCoreLength = params.outerLength - (needCore - 1) * formerCoreLength;

  uint64_t lastTileLength = maxRowCount;
  uint64_t lastCoreLastTileLength = (tailRows == 0) ? maxRowCount : tailRows;
  uint64_t tileLength = maxRowCount * kMaxRowElems;

  std::vector<uint64_t> splitSizes = optiling::BuildSplitSizeBuffer(params.sizeSplits);

  tiling->totalLength = runtime.totalLength;
  tiling->outerLength = params.outerLength;
  tiling->innerLength = params.innerLength;
  tiling->totalInnerLength = totalInnerLength;
  tiling->needCoreNum = needCore;
  tiling->tileLoopNum = tileLoopNum;
  tiling->lastCoreTileLoopNum = lastCoreTileLoopNum;
  tiling->formerCoreLength = formerCoreLength;
  tiling->tailCoreLength = tailCoreLength;
  tiling->lastTileLength = lastTileLength;
  tiling->lastCoreLastTileLength = lastCoreLastTileLength;
  tiling->tileLength = tileLength;
  optiling::CopyTilingArr<uint64_t>(tiling->splitSizes, splitSizes.data(), params.sizeSplits.size());
  tiling->splitNum = params.sizeSplits.size();

  context->SetBlockDim(needCore);
  context->SetTilingKey(4);
  return ge::GRAPH_SUCCESS;
}
}  // namespace

optiling::SplitVStrategy optiling::GetSplitVStrategyMode4()
{
  return {"mode4", MatchMode4, DoTilingMode4};
}
