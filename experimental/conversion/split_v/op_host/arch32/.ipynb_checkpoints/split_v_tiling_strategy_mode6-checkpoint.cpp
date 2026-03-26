#include "split_v_tiling_strategy.h"

namespace {
bool MatchMode6(const optiling::SplitVParams& params)
{
    uint64_t splitNum = params.sizeSplits.size();
    for(size_t i = 1; i < splitNum; ++i){
        if(params.sizeSplits[i] != 1){
            return false;
        }
    }
    return splitNum <= 16 && params.outerLength >= optiling::kTransSize && ge::GetSizeByDataType(params.dtype) == 2;
}

ge::graphStatus DoTilingMode6(const optiling::SplitVParams& params, SplitVTilingData* tiling,
                              gert::TilingContext* context)
{
    //process transpose tiling
    std::vector<int64_t> shapeVec = {16, 16}; //Todo: 16,16 is for transposing 256 data in one segment, will update after we support more flexible transpose tiling strategy
    ge::Shape srcShape(shapeVec);
    uint32_t transposeTypeIn = 1;
    uint32_t maxValue = 0;
    uint32_t minValue = 0;
    AscendC::GetTransposeMaxMinTmpSize(srcShape, sizeof(int16_t), 7, maxValue, minValue);
    const uint32_t stackBufferSize = minValue;
    // 获取Transpose Tiling参数
    AscendC::GetTransposeTilingInfo(srcShape, stackBufferSize, sizeof(int16_t), 7, tiling->confusionTransposeTilingData);
    
    const auto runtime = optiling::BuildRuntimeInfo(params, context);
    uint32_t shareBufferLength = stackBufferSize / size_t(sizeof(int16_t));
    shareBufferLength = (shareBufferLength + runtime.alignNum + 1) / runtime.alignNum * runtime.alignNum; //向上对齐

    uint32_t maxTileLength = runtime.maxTileLength - shareBufferLength * optiling::kDoubleBuffer;
    uint64_t splitNum = params.sizeSplits.size();
    uint64_t outerLength = params.outerLength;
    uint64_t innerLength = params.innerLength;
    uint64_t totalInnerLength = outerLength * innerLength;
    uint64_t maxSeg = maxTileLength / (2 * optiling::kTransSize * (splitNum + 1)); 

    uint64_t totalSeg = outerLength / optiling::kTransSize; //向下取整，保证每个segment的outerLength都是optilling::kTransSize
    uint64_t maxSegCount = totalSeg / maxSeg; //向下取整
    uint64_t needCore = std::min(runtime.coreNum, std::max(maxSegCount, 1ULL));

    uint64_t formerAssignmentNum = maxSegCount / needCore;
    uint64_t tailAssignmentNum = maxSegCount / needCore;
    uint64_t tailNum = maxSegCount % needCore;
    if(tailNum > 0){
        formerAssignmentNum += 1;
    }

    uint64_t lastCoreLastSegCount = totalSeg % maxSeg;
    uint64_t lastCorelastRowCount = outerLength % optiling::kTransSize;

    uint32_t tileLength = maxSeg * optiling::kTransSize * totalInnerLength;
    

    tiling->splitNum = static_cast<uint32_t>(splitNum);
    tiling->totalLength = runtime.totalLength;
    tiling->outerLength = params.outerLength;
    tiling->totalInnerLength = totalInnerLength;
    tiling->needCoreNum = needCore;
    tiling->maxSeg = maxSeg;
    tiling->formerAssignmentNum = formerAssignmentNum;
    tiling->tailAssignmentNum2 = tailAssignmentNum;
    tiling->lastCoreLastSegCount = lastCoreLastSegCount;
    tiling->lastCorelastRowCount = lastCorelastRowCount;
    tiling->tileLength = tileLength;
    tiling->shareBufferLength = shareBufferLength;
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
