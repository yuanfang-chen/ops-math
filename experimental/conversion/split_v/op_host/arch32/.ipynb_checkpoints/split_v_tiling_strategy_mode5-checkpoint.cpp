#include "split_v_tiling_strategy.h"

namespace {
bool MatchMode5(const optiling::SplitVParams& params)
{
  return params.outerLength == 1 && params.sizeSplits.size() >= params.coreNum;
}

ge::graphStatus DoTilingMode5(const optiling::SplitVParams& params, SplitVTilingData* tiling,
                              gert::TilingContext* context)
{
  const auto runtime = optiling::BuildRuntimeInfo(params, context);

  uint64_t splitNum = params.sizeSplits.size();
  uint64_t outerLoop = splitNum / runtime.coreNum;
  uint64_t outerTail = splitNum % runtime.coreNum;
  uint64_t needCore = outerTail;

  int formerAssignmentNum = 1;
  int tailAssignmentNum2 = 1;
  if (outerLoop > 0) {
    formerAssignmentNum = outerLoop;
    tailAssignmentNum2 = outerLoop;
    needCore = runtime.coreNum;
    if (outerTail > 0) {
      formerAssignmentNum += 1;
    }
  }

  std::vector<uint64_t> splitSizes = optiling::BuildSplitSizeBuffer(params.sizeSplits);
  std::vector<uint32_t> tileLengthArr(61);
  std::vector<uint32_t> tileLoopNumArr(61);
  std::vector<uint32_t> lastTileLengthArr(61);
  
  uint64_t outerLength = params.outerLength;
  uint64_t innerLength = params.innerLength;
  for(size_t i = 0; i < (size_t)splitNum; i++){
      uint64_t splitLength = splitSizes[i] * outerLength * innerLength;
      tileLengthArr[i] = std::min(splitLength, runtime.maxTileLength);
      tileLoopNumArr[i] = (splitLength + tileLengthArr[i] - 1) / tileLengthArr[i];
      lastTileLengthArr[i] = splitLength - (tileLoopNumArr[i] - 1) * tileLengthArr[i]; 
  }

  tiling->totalLength = runtime.totalLength;
  tiling->outerLength = params.outerLength;
  tiling->innerLength = params.innerLength;
  tiling->outerLoop = outerLoop;
  tiling->outerTail = outerTail;
  tiling->needCoreNum = needCore;
  tiling->formerAssignmentNum = formerAssignmentNum;
  tiling->tailAssignmentNum2 = tailAssignmentNum2;
  tiling->splitNum = splitNum;
  optiling::CopyTilingArr<uint64_t>(tiling->splitSizes, splitSizes.data(), splitNum);
  optiling::CopyTilingArr<uint32_t>(tiling->tileLengthArr, tileLengthArr.data(), splitNum);
  optiling::CopyTilingArr<uint32_t>(tiling->tileLoopNumArr, tileLoopNumArr.data(), splitNum);
  optiling::CopyTilingArr<uint32_t>(tiling->lastTileLengthArr, lastTileLengthArr.data(), splitNum);
  tiling->tileLength = runtime.maxTileLength;

  context->SetBlockDim(needCore);
  context->SetTilingKey(5);
  return ge::GRAPH_SUCCESS;
}
}  // namespace

optiling::SplitVStrategy optiling::GetSplitVStrategyMode5()
{
  return {"mode5", MatchMode5, DoTilingMode5};
}
