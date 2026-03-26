#include "split_v_strategy.h"

namespace {
bool MatchMode2(const optiling::SplitVParams& params)
{
  return params.splitDim == 0 || params.outerLength == 1;
}

ge::graphStatus DoTilingMode2(const optiling::SplitVParams& params, SplitVTilingData* tiling,
                              gert::TilingContext* context)
{
  const auto runtime = optiling::BuildRuntimeInfo(params, context);
  const size_t splitNum = params.sizeSplits.size();

  std::vector<uint64_t> splitSizes = optiling::BuildSplitSizeBuffer(params.sizeSplits);
  std::vector<uint64_t> needCoreNumArr(optiling::kMaxSplitNum, 0);
  std::vector<uint64_t> eachCoreLengthArr(optiling::kMaxSplitNum, 0);
  std::vector<uint64_t> lastCoreLengthArr(optiling::kMaxSplitNum, 0);
  std::vector<uint32_t> tileLoopNumArr(optiling::kMaxSplitNum, 0);
  std::vector<uint32_t> lastTileLengthArr(optiling::kMaxSplitNum, 0);
  std::vector<uint32_t> lastCoreLastTileLengthArr(optiling::kMaxSplitNum, 0);
  std::vector<uint64_t> baseOffsetArr(optiling::kMaxSplitNum, 0);
  std::vector<uint32_t> lastCoreTileLoopNumArr(optiling::kMaxSplitNum, 0);

  uint64_t offset = 0;
  uint64_t maxCoreNum = 1;
  for (size_t i = 0; i < splitNum; ++i) {
    uint64_t splitElems = params.sizeSplits[i] * params.innerLength;
    uint64_t coreLength = 0;
    uint64_t needCore = 1;
    uint64_t lastCoreLength = 0;

    if (splitElems < runtime.alignNum * 8) {
      coreLength = splitElems;
      lastCoreLength = splitElems;
    } else {
      uint64_t coreLengthTemp = (splitElems + runtime.coreNum - 1) / runtime.coreNum;
      coreLength = (coreLengthTemp > runtime.alignNum) ? coreLengthTemp : runtime.alignNum;
      needCore = (splitElems + coreLength - 1) / coreLength;
      lastCoreLength = splitElems - (needCore - 1) * coreLength;
      if (lastCoreLength < runtime.alignNum && needCore > 1) {
        lastCoreLength += coreLength;
        needCore -= 1;
      }
    }

    uint64_t tileLoopNum = 0;
    uint64_t lastTileLength = 0;
    uint64_t lastCoreTileLoopNum = 0;
    uint64_t lastCoreLastTileLength = 0;
    optiling::ComputeTileLoopInfo(coreLength, runtime.maxTileLength, tileLoopNum, lastTileLength);
    optiling::ComputeTileLoopInfo(lastCoreLength, runtime.maxTileLength, lastCoreTileLoopNum, lastCoreLastTileLength);

    needCoreNumArr[i] = needCore;
    eachCoreLengthArr[i] = coreLength;
    lastCoreLengthArr[i] = lastCoreLength;
    tileLoopNumArr[i] = static_cast<uint32_t>(tileLoopNum);
    lastCoreTileLoopNumArr[i] = static_cast<uint32_t>(lastCoreTileLoopNum);
    lastTileLengthArr[i] = static_cast<uint32_t>(lastTileLength);
    lastCoreLastTileLengthArr[i] = static_cast<uint32_t>(lastCoreLastTileLength);
    baseOffsetArr[i] = offset;
    offset += splitElems;
    maxCoreNum = std::max(maxCoreNum, needCore);
  }

  // tiling.set_totalLength(runtime.totalLength);
  // tiling.set_needCoreNumArr(needCoreNumArr.data());
  // tiling.set_eachCoreLengthArr(eachCoreLengthArr.data());
  // tiling.set_tileLoopNumArr(tileLoopNumArr.data());
  // tiling.set_lastCoreTileLoopNumArr(lastCoreTileLoopNumArr.data());
  // tiling.set_lastCoreLengthArr(lastCoreLengthArr.data());
  // tiling.set_lastCoreLastTileLengthArr(lastCoreLastTileLengthArr.data());
  // tiling.set_lastTileLengthArr(lastTileLengthArr.data());
  // tiling.set_baseOffsetArr(baseOffsetArr.data());
  // tiling.set_tileLength(runtime.maxTileLength);
  // tiling.set_needCoreNum(maxCoreNum);
  // tiling.set_splitSizes(splitSizes.data());
  // tiling.set_splitNum(splitNum);

  tiling->totalLength = runtime.totalLength;
  tiling->needCoreNum = maxCoreNum;
  tiling->splitNum = splitNum;
  tiling->tileLength = runtime.maxTileLength;
  optiling::CopyTilingArr<uint64_t>(tiling->splitSizes, splitSizes.data(), splitNum);
  optiling::CopyTilingArr<uint64_t>(tiling->needCoreNumArr, needCoreNumArr.data(), splitNum);
  optiling::CopyTilingArr<uint64_t>(tiling->eachCoreLengthArr, eachCoreLengthArr.data(), splitNum);
  optiling::CopyTilingArr<uint64_t>(tiling->lastCoreLengthArr, lastCoreLengthArr.data(), splitNum);
  optiling::CopyTilingArr<uint32_t>(tiling->tileLoopNumArr, tileLoopNumArr.data(), splitNum);
  optiling::CopyTilingArr<uint32_t>(tiling->lastCoreTileLoopNumArr, lastCoreTileLoopNumArr.data(), splitNum);
  optiling::CopyTilingArr<uint32_t>(tiling->lastTileLengthArr, lastTileLengthArr.data(), splitNum);
  optiling::CopyTilingArr<uint32_t>(tiling->lastCoreLastTileLengthArr, lastCoreLastTileLengthArr.data(), splitNum);
  optiling::CopyTilingArr<uint64_t>(tiling->baseOffsetArr, baseOffsetArr.data(), splitNum);

  context->SetBlockDim(maxCoreNum);
  context->SetTilingKey(2);
  return ge::GRAPH_SUCCESS;
}
}  // namespace

optiling::SplitVStrategy optiling::GetSplitVStrategyMode2()
{
  return {"mode2", MatchMode2, DoTilingMode2};
}
