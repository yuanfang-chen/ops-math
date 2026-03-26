#include "split_v_tiling_strategy.h"

namespace {
struct Mode3TilingState {
  std::vector<uint64_t> eachBaseSplitNumArr = std::vector<uint64_t>(optiling::kMaxSplitNum, 0);
  std::vector<uint64_t> eachBaseSplitOffsetArr = std::vector<uint64_t>(optiling::kMaxSplitNum, 0);
  std::vector<uint32_t> splitSubModeArr = std::vector<uint32_t>(optiling::kMaxSplitNum, 0);
  std::vector<uint64_t> formerOuterLoopRowNumArr = std::vector<uint64_t>(optiling::kMaxSplitNum, 0);
  std::vector<uint64_t> tailOuterLoopRowNumArr = std::vector<uint64_t>(optiling::kMaxSplitNum, 0);
  std::vector<uint64_t> needCoreNumArr = std::vector<uint64_t>(optiling::kMaxSplitNum, 0);
  std::vector<uint64_t> outerNumArr = std::vector<uint64_t>(optiling::kMaxSplitNum, 0);
  std::vector<uint64_t> tailNumArr = std::vector<uint64_t>(optiling::kMaxSplitNum, 0);

  std::vector<uint32_t> tileLoopNumArr = std::vector<uint32_t>(optiling::kMaxSplitNum, 0);
  std::vector<uint32_t> lastCoreTileLoopNumArr = std::vector<uint32_t>(optiling::kMaxSplitNum, 0);
  std::vector<uint32_t> tileLengthArr = std::vector<uint32_t>(optiling::kMaxSplitNum, 0);
  std::vector<uint32_t> lastCoreTileLengthArr = std::vector<uint32_t>(optiling::kMaxSplitNum, 0);
  std::vector<uint32_t> lastTileLengthArr = std::vector<uint32_t>(optiling::kMaxSplitNum, 0);
  std::vector<uint32_t> lastCoreLastTileLengthArr = std::vector<uint32_t>(optiling::kMaxSplitNum, 0);
};

bool MatchMode3(const optiling::SplitVParams& params)
{
  (void)params;
  return true;
}

void DoTilingSub5(Mode3TilingState& state, uint64_t idx, uint64_t rowElems, uint64_t ubElems, uint64_t alignNum)
{
  uint64_t rowCount = ubElems / rowElems;
  rowCount = rowCount / alignNum * alignNum;
  state.tileLengthArr[idx] = static_cast<uint32_t>(rowCount * rowElems);
  state.tileLoopNumArr[idx] =
      static_cast<uint32_t>((state.formerOuterLoopRowNumArr[idx] + rowCount - 1) / rowCount);
  state.lastTileLengthArr[idx] = static_cast<uint32_t>(
      (state.formerOuterLoopRowNumArr[idx] - (state.tileLoopNumArr[idx] - 1) * rowCount) * rowElems);
  state.lastCoreTileLengthArr[idx] = state.tileLengthArr[idx];
  state.lastCoreTileLoopNumArr[idx] =
      static_cast<uint32_t>((state.tailOuterLoopRowNumArr[idx] + rowCount - 1) / rowCount);
  state.lastCoreLastTileLengthArr[idx] = static_cast<uint32_t>(
      (state.tailOuterLoopRowNumArr[idx] - (state.lastCoreTileLoopNumArr[idx] - 1) * rowCount) * rowElems);
}

void DoTilingSingleRow(Mode3TilingState& state, uint64_t idx, uint64_t rowElems)
{
  state.tileLengthArr[idx] = static_cast<uint32_t>(rowElems);
  state.tileLoopNumArr[idx] = 1;
  state.lastTileLengthArr[idx] = static_cast<uint32_t>(rowElems);
  state.lastCoreTileLengthArr[idx] = state.tileLengthArr[idx];
  state.lastCoreTileLoopNumArr[idx] = state.tileLoopNumArr[idx];
  state.lastCoreLastTileLengthArr[idx] = state.lastTileLengthArr[idx];
}

void DoTilingSub2(Mode3TilingState& state, uint64_t idx, uint64_t rowElems, uint64_t ubElems)
{
  uint64_t rowCount = ubElems / rowElems;
  rowCount = std::min(rowCount, optiling::kBlockCountRestraint);
  uint64_t rows = state.formerOuterLoopRowNumArr[idx];
  state.tileLengthArr[idx] = static_cast<uint32_t>(rowElems * rowCount);
  state.tileLoopNumArr[idx] = static_cast<uint32_t>((rows + rowCount - 1) / rowCount);
  state.lastTileLengthArr[idx] =
      static_cast<uint32_t>(rows * rowElems - (state.tileLoopNumArr[idx] - 1) * state.tileLengthArr[idx]);
  rows = state.tailOuterLoopRowNumArr[idx];
  state.lastCoreTileLengthArr[idx] = static_cast<uint32_t>(rowElems * rowCount);
  state.lastCoreTileLoopNumArr[idx] = static_cast<uint32_t>((rows + rowCount - 1) / rowCount);
  state.lastCoreLastTileLengthArr[idx] = static_cast<uint32_t>(
      rows * rowElems - (state.lastCoreTileLoopNumArr[idx] - 1) * state.lastCoreTileLengthArr[idx]);
}

void DoTilingSub1(Mode3TilingState& state, uint64_t idx, uint64_t rowElems, uint64_t ubElems)
{
  state.tileLengthArr[idx] = static_cast<uint32_t>(ubElems);
  state.tileLoopNumArr[idx] = static_cast<uint32_t>((rowElems + ubElems - 1) / ubElems);
  state.lastTileLengthArr[idx] =
      static_cast<uint32_t>(rowElems - (state.tileLoopNumArr[idx] - 1) * ubElems);
  state.lastCoreTileLengthArr[idx] = state.tileLengthArr[idx];
  state.lastCoreTileLoopNumArr[idx] = state.tileLoopNumArr[idx];
  state.lastCoreLastTileLengthArr[idx] = state.lastTileLengthArr[idx];
}

uint64_t DetermineSubMode(uint64_t rowElems, uint64_t maxTileLength, uint64_t alignNum, uint64_t rowElemOffset,
                          uint64_t stride)
{
  if (rowElems > maxTileLength) {
    return 1;
  }

  if (rowElems % alignNum == 0) {
    stride -= rowElems;
    if (stride <= optiling::kGapRestraint * alignNum && stride % alignNum == 0 && rowElemOffset % alignNum == 0 &&
        rowElems / alignNum <= optiling::kBlockLenRestraint) {
      return 2;
    }
    return 3;
  }

  if (rowElems >= alignNum) {
    return 4;
  }
  return 5;
}

ge::graphStatus DoTilingMode3(const optiling::SplitVParams& params, SplitVTilingData* tiling,
                              gert::TilingContext* context)
{
  const auto runtime = optiling::BuildRuntimeInfo(params, context);
  const uint64_t coreNum =
      std::min(runtime.coreNum, (runtime.totalLength + runtime.alignNum - 1) / runtime.alignNum);

  Mode3TilingState state;

  uint64_t rowElemsOffset = 0;
  uint64_t maxCoreNum = 1;
  for (size_t i = 0; i < params.sizeSplits.size(); ++i) {
    uint64_t rowElems = params.sizeSplits[i] * params.innerLength;
    uint64_t outer = params.outerLength / coreNum;
    uint64_t tail = params.outerLength % coreNum;
    uint64_t needCore = tail;
    uint64_t rowNum1 = 1;
    uint64_t rowNum2 = 1;

    if (outer > 0) {
      needCore = coreNum;
      rowNum1 = tail > 0 ? outer + 1 : outer;
      rowNum2 = outer;
    }

    if (rowNum2 * rowElems < runtime.alignNum) {
      needCore = 1;
      rowNum1 = params.outerLength;
      rowNum2 = params.outerLength;
    }

    uint64_t splitSubMode =
        DetermineSubMode(rowElems, runtime.maxTileLength, runtime.alignNum, rowElemsOffset,
                         runtime.totalLength / params.outerLength);
    state.eachBaseSplitNumArr[i] = rowElems;
    state.eachBaseSplitOffsetArr[i] = rowElemsOffset;
    state.splitSubModeArr[i] = splitSubMode;
    state.formerOuterLoopRowNumArr[i] = rowNum1;
    state.tailOuterLoopRowNumArr[i] = rowNum2;
    state.needCoreNumArr[i] = needCore;
    state.outerNumArr[i] = outer;
    state.tailNumArr[i] = tail;
    rowElemsOffset += rowElems;
    maxCoreNum = std::max(maxCoreNum, needCore);
  }

  tiling->totalLength = runtime.totalLength;
  tiling->tileLength = runtime.maxTileLength;
  tiling->outerLength = params.outerLength;
  tiling->totalInnerLength = runtime.totalLength / params.outerLength;
  tiling->innerLength = params.innerLength;
  optiling::CopyTilingArr<uint64_t>(tiling->splitSizes, params.sizeSplits.data(), params.sizeSplits.size());
  optiling::CopyTilingArr<uint64_t>(tiling->needCoreNumArr, state.needCoreNumArr.data(), params.sizeSplits.size());
  optiling::CopyTilingArr<uint64_t>(tiling->eachBaseSplitNumArr, state.eachBaseSplitNumArr.data(), params.sizeSplits.size());
  optiling::CopyTilingArr<uint64_t>(tiling->eachBaseSplitOffsetArr, state.eachBaseSplitOffsetArr.data(), params.sizeSplits.size());
  optiling::CopyTilingArr<uint32_t>(tiling->splitSubModeArr, state.splitSubModeArr.data(), params.sizeSplits.size());
  optiling::CopyTilingArr<uint64_t>(tiling->formerOuterLoopRowNumArr, state.formerOuterLoopRowNumArr.data(), params.sizeSplits.size());
  optiling::CopyTilingArr<uint64_t>(tiling->tailOuterLoopRowNumArr, state.tailOuterLoopRowNumArr.data(), params.sizeSplits.size());
  optiling::CopyTilingArr<uint64_t>(tiling->outerNumArr, state.outerNumArr.data(), params.sizeSplits.size());
  optiling::CopyTilingArr<uint64_t>(tiling->tailNumArr, state.tailNumArr.data(), params.sizeSplits.size());
  tiling->splitNum = params.sizeSplits.size();

  for (size_t i = 0; i < params.sizeSplits.size(); ++i) {
    uint64_t rowElems = params.sizeSplits[i] * params.innerLength;
    switch (state.splitSubModeArr[i]) {
      case 1:
        DoTilingSub1(state, i, rowElems, runtime.maxTileLength);
        break;
      case 2:
        DoTilingSub2(state, i, rowElems, runtime.maxTileLength);
        break;
      case 3:
      case 4:
        DoTilingSingleRow(state, i, rowElems);
        break;
      case 5:
        DoTilingSub5(state, i, rowElems, runtime.maxTileLength, runtime.alignNum);
        break;
      default:
        break;
    }
  }

  optiling::CopyTilingArr<uint32_t>(tiling->tileLengthArr, state.tileLengthArr.data(), params.sizeSplits.size());
  optiling::CopyTilingArr<uint32_t>(tiling->lastCoreTileLengthArr, state.lastCoreTileLengthArr.data(), params.sizeSplits.size());
  optiling::CopyTilingArr<uint32_t>(tiling->tileLoopNumArr, state.tileLoopNumArr.data(), params.sizeSplits.size());
  optiling::CopyTilingArr<uint32_t>(tiling->lastCoreTileLoopNumArr, state.lastCoreTileLoopNumArr.data(), params.sizeSplits.size());
  optiling::CopyTilingArr<uint32_t>(tiling->lastTileLengthArr, state.lastTileLengthArr.data(), params.sizeSplits.size());
  optiling::CopyTilingArr<uint32_t>(tiling->lastCoreLastTileLengthArr, state.lastCoreLastTileLengthArr.data(), params.sizeSplits.size());

  // printf("totalLength: %lu, tileLength:%u\n", tiling->totalLength, tiling->tileLength);
  context->SetTilingKey(3);
  context->SetBlockDim(maxCoreNum);
  return ge::GRAPH_SUCCESS;
}
}  // namespace

optiling::SplitVStrategy optiling::GetSplitVStrategyMode3()
{
  return {"mode3", MatchMode3, DoTilingMode3};
}
