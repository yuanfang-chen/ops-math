#include "split_v_tiling_strategy.h"

namespace {
bool MatchMode1(const optiling::SplitVParams& params)
{
  return params.sizeSplits.size() == 1;
}

ge::graphStatus DoTilingMode1(const optiling::SplitVParams& params, SplitVTilingData* tiling,
                              gert::TilingContext* context)
{
  const auto runtime = optiling::BuildRuntimeInfo(params, context);
  uint64_t coreNum = std::min(runtime.coreNum, (runtime.totalLength + runtime.alignNum - 1) / runtime.alignNum);
  uint64_t formerCoreLength = runtime.totalLength / coreNum;
  uint64_t tailCoreLength = runtime.totalLength - formerCoreLength * (coreNum - 1);

  uint64_t tileLoopNum = 0;
  uint64_t lastTileLength = 0;
  uint64_t tileLength = runtime.maxTileLength;
  optiling::ComputeTileLoopInfo(formerCoreLength, tileLength, tileLoopNum, lastTileLength);

  uint64_t lastCoreTileLoopNum = 0;
  uint64_t lastCoreLastTileLength = 0;
  uint64_t lastCoreTileLength = runtime.maxTileLength;
  optiling::ComputeTileLoopInfo(tailCoreLength, lastCoreTileLength, lastCoreTileLoopNum, lastCoreLastTileLength);


  tiling->totalLength = runtime.totalLength;
  tiling->needCoreNum = coreNum;
  tiling->formerCoreLength = formerCoreLength;
  tiling->tailCoreLength = tailCoreLength;
  tiling->tileLoopNum = tileLoopNum;
  tiling->lastTileLength = lastTileLength;
  tiling->tileLength = tileLength;
  tiling->lastCoreTileLoopNum = lastCoreTileLoopNum;
  tiling->lastCoreLastTileLength = lastCoreLastTileLength;
  tiling->lastCoreTileLength = lastCoreTileLength;

  // tiling.set_totalLength(runtime.totalLength);
  // tiling.set_needCoreNum(coreNum);
  // tiling.set_formerCoreLength(formerCoreLength);
  // tiling.set_tailCoreLength(tailCoreLength);
  // tiling.set_tileLoopNum(tileLoopNum);
  // tiling.set_lastTileLength(lastTileLength);
  // tiling.set_tileLength(tileLength);
  // tiling.set_lastCoreTileLoopNum(lastCoreTileLoopNum);
  // tiling.set_lastCoreLastTileLength(lastCoreLastTileLength);
  // tiling.set_lastCoreTileLength(lastCoreTileLength);

  context->SetBlockDim(coreNum);
  // printf("coreNum: %lu, formerCoreLength: %lu, tailCoreLength: %lu, tileLoopNum: %lu, lastTileLength: %lu, tileLength: %lu, lastCoreTileLoopNum: %lu, lastCoreLastTileLength: %lu, lastCoreTileLength: %lu\n", coreNum, formerCoreLength, tailCoreLength, tileLoopNum, lastTileLength, tileLength, lastCoreTileLoopNum, lastCoreLastTileLength, lastCoreTileLength);
  // printf("tiling->needCoreNum: %lu, tiling->formerCoreLength: %lu, tiling->tailCoreLength: %lu, tiling->tileLoopNum: %lu, tiling->lastTileLength: %lu, tiling->tileLength: %lu, tiling->lastCoreTileLoopNum: %lu, tiling->lastCoreLastTileLength: %lu, tiling->lastCoreTileLength: %lu\n", tiling->needCoreNum, tiling->formerCoreLength, tiling->tailCoreLength, tiling->tileLoopNum, tiling->lastTileLength, tiling->tileLength, tiling->lastCoreTileLoopNum, tiling->lastCoreLastTileLength, tiling->lastCoreTileLength);
  context->SetTilingKey(1);
  return ge::GRAPH_SUCCESS;
}
}  // namespace

optiling::SplitVStrategy optiling::GetSplitVStrategyMode1()
{
  return {"mode1", MatchMode1, DoTilingMode1};
}
