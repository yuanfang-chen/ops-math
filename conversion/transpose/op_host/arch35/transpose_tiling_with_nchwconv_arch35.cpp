/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
 
/*!
 * \file transpose_tiling_with_nchwconv_arch35.cpp
 * \brief transpose_tiling_nchwconv_arch35
 */
#include "transpose_tiling_with_nchwconv_arch35.h"
 
namespace optiling {
namespace TransposeWithVCONV {
static constexpr int8_t BUFFER_NUM = 2;
static constexpr size_t SYS_WORKSPACE_SIZE = static_cast<size_t>(16) * 1024 * 1024;
static constexpr int64_t rTransElem = 16;
static constexpr int64_t cTransElem = 16;
 
 
void TransposeVCONVTiling::CalcBasiceInfo()
{
    basicInfo_.availableUbSize = platInfo_.ubSize / 2 / BUFFER_NUM;
    basicInfo_.rLen = shapeInfo_.reducedInShape[0];
    basicInfo_.cLen = shapeInfo_.reducedInShape[1];
    basicInfo_.rAlignBlock = Ops::Base::CeilDiv(basicInfo_.rLen, rTransElem);
    basicInfo_.cAlignBlock = Ops::Base::CeilDiv(basicInfo_.cLen, cTransElem);
    basicInfo_.rAlignBlockElem = basicInfo_.rAlignBlock * rTransElem;
    basicInfo_.cAlignBlockElem = basicInfo_.cAlignBlock * cTransElem;
}
 
 
void TransposeVCONVTiling::CalcRSplitInfo()
{
    //r分核之后，rBlockFactor 和
    rCoreSplitInfo_.AlignBlockFactor = Ops::Base::CeilDiv(basicInfo_.rAlignBlock, platInfo_.coreNum);
    rCoreSplitInfo_.BlockFactor = rCoreSplitInfo_.AlignBlockFactor * rTransElem;
    rCoreSplitInfo_.BlockCount = Ops::Base::CeilDiv(basicInfo_.rAlignBlock, rCoreSplitInfo_.AlignBlockFactor);
    rCoreSplitInfo_.AlignBlockTailFactor = basicInfo_.rAlignBlock - (rCoreSplitInfo_.BlockCount - 1) * rCoreSplitInfo_.AlignBlockFactor;
    rCoreSplitInfo_.BlockTailFactor = rCoreSplitInfo_.AlignBlockTailFactor * rTransElem;
    basicInfo_.usedCoreNum = rCoreSplitInfo_.BlockCount;
    basicInfo_.isRSplit = true;
}
 
 
void TransposeVCONVTiling::CalcCSplitInfo()
{
    cCoreSplitInfo_.AlignBlockFactor = Ops::Base::CeilDiv(basicInfo_.cAlignBlock, platInfo_.coreNum);
    cCoreSplitInfo_.BlockFactor = cCoreSplitInfo_.AlignBlockFactor * cTransElem;
    cCoreSplitInfo_.BlockCount = Ops::Base::CeilDiv(basicInfo_.cAlignBlock, cCoreSplitInfo_.AlignBlockFactor);
    cCoreSplitInfo_.AlignBlockTailFactor = basicInfo_.cAlignBlock - (cCoreSplitInfo_.BlockCount - 1) * cCoreSplitInfo_.AlignBlockFactor;
    cCoreSplitInfo_.BlockTailFactor = cCoreSplitInfo_.AlignBlockTailFactor * cTransElem;
    basicInfo_.usedCoreNum = cCoreSplitInfo_.BlockCount;
}

void TransposeVCONVTiling::FillBlockPara(CoreSplitPara& coreSplitPara, CoreSplitInfo& corePara)
{
    coreSplitPara.set_AlignBlockFactor(corePara.AlignBlockFactor);
    coreSplitPara.set_BlockFactor(corePara.BlockFactor);
    coreSplitPara.set_BlockCount(corePara.BlockCount);
    coreSplitPara.set_AlignBlockTailFactor(corePara.AlignBlockTailFactor);
    coreSplitPara.set_BlockTailFactor(corePara.BlockTailFactor);
}

void TransposeVCONVTiling::FillUbPara(UbSplitPara& ubSplitPara, UbParamInfo& ubPara)
{
    ubSplitPara.set_MainCoreUbAlignFactor(ubPara.MainCoreUbAlignFactor);
    ubSplitPara.set_MainCoreUbFactor(ubPara.MainCoreUbFactor);
    ubSplitPara.set_MainCoreUbCount(ubPara.MainCoreUbCount);
    ubSplitPara.set_MainCoreTailUbAlignFactor(ubPara.MainCoreTailUbAlignFactor);
    ubSplitPara.set_MainCoreTailUbFactor(ubPara.MainCoreTailUbFactor);
    ubSplitPara.set_TailCoreUbAlignFactor(ubPara.TailCoreUbAlignFactor);
    ubSplitPara.set_TailCoreUbFactor(ubPara.TailCoreUbFactor);
    ubSplitPara.set_TailCoreUbCount(ubPara.TailCoreUbCount);
    ubSplitPara.set_TailCoreTailUbAlignFactor(ubPara.TailCoreTailUbAlignFactor);
    ubSplitPara.set_TailCoreTailUbFactor(ubPara.TailCoreTailUbFactor);

}

void TransposeVCONVTiling::WriteTilingData()
{
    tiling_.set_availableUbSize(basicInfo_.availableUbSize);
    tiling_.set_usedCoreNum(basicInfo_.usedCoreNum);
    tiling_.set_mainCoreComputeLoopCount(basicInfo_.mainCoreComputeLoopCount);
    tiling_.set_tailCoreComputeLoopCount(basicInfo_.tailCoreComputeLoopCount);
    tiling_.set_rLen(basicInfo_.rLen);
    tiling_.set_cLen(basicInfo_.cLen);
    tiling_.set_rTransElem(rTransElem);
    tiling_.set_cTransElem(cTransElem);
    tiling_.set_rAlignBlock(basicInfo_.rAlignBlock);
    tiling_.set_cAlignBlock(basicInfo_.cAlignBlock);
    tiling_.set_rAlignBlockElem(basicInfo_.rAlignBlockElem);
    tiling_.set_cAlignBlockElem(basicInfo_.cAlignBlockElem);
    tiling_.set_isRSplit(basicInfo_.isRSplit);
    tiling_.set_isRCSplit(basicInfo_.isRCSplit);
    FillBlockPara(tiling_.rSplitPara, rCoreSplitInfo_);
    FillBlockPara(tiling_.cSplitPara, cCoreSplitInfo_);
    FillUbPara(tiling_.rUbSplitPara, rUbParamInfo_);
    FillUbPara(tiling_.cUbSplitPara, cUbParamInfo_);
 
    tiling_.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(tiling_.GetDataSize());
}
 
void TransposeVCONVTiling::PrintTilingData()
{
    OP_LOGD(context_->GetNodeName(), "Entering PrintTilingData.");
    OP_LOGD(
        context_->GetNodeName(),
        "availableUbSize: %d, usedCoreNum: %d, mainCoreComputeLoopCount: %d, tailCoreComputeLoopCount: %d, rLen: %d, \
        cLen: %d, rTransElem: %d, cTransElem: %d, rAlignBlock: %d, cAlignBlock: %d, rAlignBlockElem: %d, \
        cAlignBlockElem: %d, isRSplit: %d, isRCSplit: %d",
        basicInfo_.availableUbSize, basicInfo_.usedCoreNum, basicInfo_.mainCoreComputeLoopCount,
        basicInfo_.tailCoreComputeLoopCount, basicInfo_.rLen, basicInfo_.cLen, rTransElem,
        cTransElem, basicInfo_.rAlignBlock, basicInfo_.cAlignBlock, basicInfo_.rAlignBlockElem,
        basicInfo_.cAlignBlockElem, basicInfo_.isRSplit, basicInfo_.isRCSplit);
    OP_LOGD(
        context_->GetNodeName(),
        "core split info is: rAlignBlockFactor: %d, rBlockFactor: %d, rBlockCount: %d, rAlignBlockTailFactor: %d, \
        rBlockTailFactor: %d, cAlignBlockFactor: %d, cBlockFactor: %d, cBlockCount: %d, cAlignBlockTailFactor: %d, \
        cBlockTailFactor: %d",
        rCoreSplitInfo_.AlignBlockFactor, rCoreSplitInfo_.BlockFactor, rCoreSplitInfo_.BlockCount,
        rCoreSplitInfo_.AlignBlockTailFactor, rCoreSplitInfo_.BlockTailFactor, cCoreSplitInfo_.AlignBlockFactor,
        cCoreSplitInfo_.BlockFactor, cCoreSplitInfo_.BlockCount, cCoreSplitInfo_.AlignBlockTailFactor,
        cCoreSplitInfo_.BlockTailFactor);
 
    OP_LOGD(
        context_->GetNodeName(),
        "r ub params info is: rMainCoreUbAlignFactor: %d, rMainCoreUbFactor: %d, rMainCoreUbCount: %d, \
        rMainCoreTailUbAlignFactor: %d, rMainCoreTailUbFactor: %d, rTailCoreUbAlignFactor: %d, rTailCoreUbFactor: %d, \
        rTailCoreUbCount: %d, rTailCoreTailUbAlignFactor: %d, rTailCoreTailUbFactor: %d", 
        rUbParamInfo_.MainCoreUbAlignFactor, rUbParamInfo_.MainCoreUbFactor, rUbParamInfo_.MainCoreUbCount,
        rUbParamInfo_.MainCoreTailUbAlignFactor, rUbParamInfo_.MainCoreTailUbFactor,
        rUbParamInfo_.TailCoreUbAlignFactor,rUbParamInfo_.TailCoreUbFactor, rUbParamInfo_.TailCoreUbCount, 
        rUbParamInfo_.TailCoreTailUbAlignFactor, rUbParamInfo_.TailCoreTailUbFactor);
    OP_LOGD(
        context_->GetNodeName(),
        "c ub params info is :cMainCoreUbAlignFactor: %d, cMainCoreUbFactor: %d, cMainCoreUbCount: %d, \
        cMainCoreTailUbAlignFactor: %d, cMainCoreTailUbFactor: %d, cTailCoreUbAlignFactor: %d, cTailCoreUbFactor: %d, \
        cTailCoreUbCount: %d, cTailCoreTailUbAlignFactor: %d, cTailCoreTailUbFactor: %d",
        cUbParamInfo_.MainCoreUbAlignFactor, cUbParamInfo_.MainCoreUbFactor, cUbParamInfo_.MainCoreUbCount,
        cUbParamInfo_.MainCoreTailUbAlignFactor, cUbParamInfo_.MainCoreTailUbFactor, 
        cUbParamInfo_.TailCoreUbAlignFactor, cUbParamInfo_.TailCoreUbFactor, cUbParamInfo_.TailCoreUbCount, 
        cUbParamInfo_.TailCoreTailUbAlignFactor, cUbParamInfo_.TailCoreTailUbFactor);
}
 
ge::graphStatus TransposeVCONVTiling::SetTilingKeyAndCore()
{
    tilingKey_ = static_cast<uint64_t>(SplitMode::VCONV_TRANSPOSE);
    context_->SetTilingKey(tilingKey_);
    OP_CHECK_IF(
        context_->SetBlockDim(basicInfo_.usedCoreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context_->GetNodeName(), "Set used core num is failed!"),
        return ge::GRAPH_FAILED);
 
    size_t* workspaces = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspaces);
    workspaces[0] = SYS_WORKSPACE_SIZE;
 
    return ge::GRAPH_SUCCESS;
}
 
void TransposeVCONVTiling::CalcCFullLoadRUbSplitInfo()
{
    //ubParamInfo_.moveFlag = true;
    if (rCoreSplitInfo_.BlockFactor * basicInfo_.cAlignBlockElem * shapeInfo_.eleLenInBytes <= basicInfo_.availableUbSize)
    {
        // ub全载
        // r 方向
        //主核ub参数
        OP_LOGD(context_->GetNodeName(), "Entering CalcCFullLoadRUbSplitInfo if branch");
        rUbParamInfo_.MainCoreUbAlignFactor = rCoreSplitInfo_.AlignBlockFactor;
        rUbParamInfo_.MainCoreUbFactor = rCoreSplitInfo_.BlockFactor;
        rUbParamInfo_.MainCoreUbCount = 1;
        rUbParamInfo_.MainCoreTailUbAlignFactor = rUbParamInfo_.MainCoreUbAlignFactor;
        rUbParamInfo_.MainCoreTailUbFactor = rUbParamInfo_.MainCoreUbFactor;
 
        //尾核ub参数
        rUbParamInfo_.TailCoreUbAlignFactor = rCoreSplitInfo_.AlignBlockTailFactor;
        rUbParamInfo_.TailCoreUbFactor = rCoreSplitInfo_.BlockTailFactor;
        rUbParamInfo_.TailCoreUbCount = 1;
        rUbParamInfo_.TailCoreTailUbAlignFactor = rUbParamInfo_.TailCoreUbAlignFactor;
        rUbParamInfo_.TailCoreTailUbFactor = rUbParamInfo_.TailCoreUbFactor;
 
        // c 方向ub参数
        cUbParamInfo_.MainCoreUbAlignFactor = basicInfo_.cAlignBlock;
        cUbParamInfo_.MainCoreUbFactor = basicInfo_.cAlignBlockElem;
        cUbParamInfo_.MainCoreUbCount = 1; 
        cUbParamInfo_.MainCoreTailUbAlignFactor = cUbParamInfo_.MainCoreUbAlignFactor;
        cUbParamInfo_.MainCoreTailUbFactor = cUbParamInfo_.MainCoreUbFactor;
        //尾核
        cUbParamInfo_.TailCoreUbAlignFactor = basicInfo_.cAlignBlock;
        cUbParamInfo_.TailCoreUbFactor = basicInfo_.cAlignBlockElem;
        cUbParamInfo_.TailCoreUbCount = 1;
        cUbParamInfo_.TailCoreTailUbAlignFactor = cUbParamInfo_.TailCoreUbAlignFactor;
        cUbParamInfo_.TailCoreTailUbFactor = cUbParamInfo_.TailCoreUbFactor;
        basicInfo_.mainCoreComputeLoopCount = 1;
        basicInfo_.tailCoreComputeLoopCount = 1;

        cCoreSplitInfo_.AlignBlockFactor = basicInfo_.cAlignBlock;
        cCoreSplitInfo_.BlockFactor = basicInfo_.cAlignBlockElem;
        cCoreSplitInfo_.BlockCount = 1;
        cCoreSplitInfo_.AlignBlockTailFactor = cCoreSplitInfo_.AlignBlockFactor;
        cCoreSplitInfo_.BlockTailFactor = cCoreSplitInfo_.BlockFactor;
    } else {
        // r 不能ub全载， ub能容纳多少 r方向的长度
        //主核ub参数
        OP_LOGD(context_->GetNodeName(), "Entering CalcCFullLoadRUbSplitInfo else branch");
        rUbParamInfo_.MainCoreUbAlignFactor = basicInfo_.availableUbSize / shapeInfo_.eleLenInBytes / basicInfo_.cAlignBlockElem / rTransElem;
        rUbParamInfo_.MainCoreUbFactor = rUbParamInfo_.MainCoreUbAlignFactor * rTransElem;
        rUbParamInfo_.MainCoreUbCount = Ops::Base::CeilDiv(rCoreSplitInfo_.BlockFactor, rUbParamInfo_.MainCoreUbFactor);
        rUbParamInfo_.MainCoreTailUbAlignFactor = rCoreSplitInfo_.AlignBlockFactor - (rUbParamInfo_.MainCoreUbCount - 1) * rUbParamInfo_.MainCoreUbAlignFactor;
        rUbParamInfo_.MainCoreTailUbFactor = rUbParamInfo_.MainCoreTailUbAlignFactor * rTransElem;
    
        //尾核ub参数
        rUbParamInfo_.TailCoreUbAlignFactor = (rUbParamInfo_.MainCoreUbAlignFactor >= rCoreSplitInfo_.AlignBlockTailFactor) ? rCoreSplitInfo_.AlignBlockTailFactor : rUbParamInfo_.MainCoreUbAlignFactor;
        rUbParamInfo_.TailCoreUbFactor = rUbParamInfo_.TailCoreUbAlignFactor * rTransElem;
        rUbParamInfo_.TailCoreUbCount = Ops::Base::CeilDiv(rCoreSplitInfo_.BlockTailFactor, rUbParamInfo_.TailCoreUbFactor);
        rUbParamInfo_.TailCoreTailUbAlignFactor = rCoreSplitInfo_.AlignBlockTailFactor - (rUbParamInfo_.TailCoreUbCount - 1) * rUbParamInfo_.TailCoreUbAlignFactor;
        rUbParamInfo_.TailCoreTailUbFactor = rUbParamInfo_.TailCoreTailUbAlignFactor * rTransElem;
 
        // c 方向ub参数
        cUbParamInfo_.MainCoreUbAlignFactor = basicInfo_.cAlignBlock;;
        cUbParamInfo_.MainCoreUbFactor = basicInfo_.cAlignBlockElem;
        cUbParamInfo_.MainCoreUbCount = 1; 
        cUbParamInfo_.MainCoreTailUbAlignFactor = cUbParamInfo_.MainCoreUbAlignFactor;
        cUbParamInfo_.MainCoreTailUbFactor = cUbParamInfo_.MainCoreUbFactor;
        //尾核
        cUbParamInfo_.TailCoreUbAlignFactor = basicInfo_.cAlignBlock;
        cUbParamInfo_.TailCoreUbFactor = basicInfo_.cAlignBlockElem;
        cUbParamInfo_.TailCoreUbCount = 1;
        cUbParamInfo_.TailCoreTailUbAlignFactor = cUbParamInfo_.TailCoreUbAlignFactor;
        cUbParamInfo_.TailCoreTailUbFactor = cUbParamInfo_.TailCoreUbFactor;

        basicInfo_.mainCoreComputeLoopCount = rUbParamInfo_.MainCoreUbCount;
        basicInfo_.tailCoreComputeLoopCount = rUbParamInfo_.TailCoreUbCount;

        cCoreSplitInfo_.AlignBlockFactor = basicInfo_.cAlignBlock;
        cCoreSplitInfo_.BlockFactor = basicInfo_.cAlignBlockElem;
        cCoreSplitInfo_.BlockCount = 1;
        cCoreSplitInfo_.AlignBlockTailFactor = cCoreSplitInfo_.AlignBlockFactor;
        cCoreSplitInfo_.BlockTailFactor = cCoreSplitInfo_.BlockFactor;
    }
}
 
void TransposeVCONVTiling::CalcRFullLoadCUbSplitInfo()
{
    if (cCoreSplitInfo_.BlockFactor * basicInfo_.rAlignBlockElem * shapeInfo_.eleLenInBytes <= basicInfo_.availableUbSize)
    {
        OP_LOGD(context_->GetNodeName(), "Entering CalcRFullLoadCUbSplitInfo if branch");
        //ub 全载
        //主核ub参数 r 方向
        rUbParamInfo_.MainCoreUbAlignFactor = basicInfo_.rAlignBlock;
        rUbParamInfo_.MainCoreUbFactor = basicInfo_.rAlignBlockElem;
        rUbParamInfo_.MainCoreUbCount = 1;
        rUbParamInfo_.MainCoreTailUbAlignFactor = rUbParamInfo_.MainCoreUbAlignFactor;
        rUbParamInfo_.MainCoreTailUbFactor = rUbParamInfo_.MainCoreUbFactor;
 
        //尾核ub参数
        rUbParamInfo_.TailCoreUbAlignFactor = basicInfo_.rAlignBlock;
        rUbParamInfo_.TailCoreUbFactor = basicInfo_.rAlignBlockElem;
        rUbParamInfo_.TailCoreUbCount = 1;
        rUbParamInfo_.TailCoreTailUbAlignFactor = rUbParamInfo_.TailCoreUbAlignFactor;
        rUbParamInfo_.TailCoreTailUbFactor = rUbParamInfo_.TailCoreUbFactor;
 
        // c 方向ub参数
        cUbParamInfo_.MainCoreUbAlignFactor = cCoreSplitInfo_.AlignBlockFactor;
        cUbParamInfo_.MainCoreUbFactor = cCoreSplitInfo_.BlockFactor;
        cUbParamInfo_.MainCoreUbCount = 1; 
        cUbParamInfo_.MainCoreTailUbAlignFactor = cUbParamInfo_.MainCoreUbAlignFactor;
        cUbParamInfo_.MainCoreTailUbFactor = cUbParamInfo_.MainCoreUbFactor;
        //尾核
        cUbParamInfo_.TailCoreUbAlignFactor = cCoreSplitInfo_.AlignBlockTailFactor;
        cUbParamInfo_.TailCoreUbFactor = cCoreSplitInfo_.BlockTailFactor;
        cUbParamInfo_.TailCoreUbCount = 1;
        cUbParamInfo_.TailCoreTailUbAlignFactor = cUbParamInfo_.TailCoreUbAlignFactor;
        cUbParamInfo_.TailCoreTailUbFactor = cUbParamInfo_.TailCoreUbFactor;
        basicInfo_.mainCoreComputeLoopCount = 1;
        basicInfo_.tailCoreComputeLoopCount = 1;
 
        rCoreSplitInfo_.AlignBlockFactor = basicInfo_.rAlignBlock;
        rCoreSplitInfo_.BlockFactor = basicInfo_.rAlignBlockElem;
        rCoreSplitInfo_.BlockCount = 1;
        rCoreSplitInfo_.AlignBlockTailFactor = rCoreSplitInfo_.AlignBlockFactor;
        rCoreSplitInfo_.BlockTailFactor = rCoreSplitInfo_.BlockFactor;
    } else {
        OP_LOGD(context_->GetNodeName(), "Entering CalcRFullLoadCUbSplitInfo else branch");
        // c ub 非 全载
        //主核ub参数 r 方向
        rUbParamInfo_.MainCoreUbAlignFactor = basicInfo_.rAlignBlock;
        rUbParamInfo_.MainCoreUbFactor = basicInfo_.rAlignBlockElem;
        rUbParamInfo_.MainCoreUbCount = 1;
        rUbParamInfo_.MainCoreTailUbAlignFactor = rUbParamInfo_.MainCoreUbAlignFactor;
        rUbParamInfo_.MainCoreTailUbFactor = rUbParamInfo_.MainCoreUbFactor;
 
        //尾核ub参数
        rUbParamInfo_.TailCoreUbAlignFactor = basicInfo_.rAlignBlock;
        rUbParamInfo_.TailCoreUbFactor = basicInfo_.rAlignBlockElem;
        rUbParamInfo_.TailCoreUbCount = 1;
        rUbParamInfo_.TailCoreTailUbAlignFactor = rUbParamInfo_.TailCoreUbAlignFactor;
        rUbParamInfo_.TailCoreTailUbFactor = rUbParamInfo_.TailCoreUbFactor;
 
        // c 方向ub参数
        cUbParamInfo_.MainCoreUbAlignFactor = basicInfo_.availableUbSize / shapeInfo_.eleLenInBytes / basicInfo_.rAlignBlockElem / cTransElem;
        cUbParamInfo_.MainCoreUbFactor = cUbParamInfo_.MainCoreUbAlignFactor * cTransElem;
        cUbParamInfo_.MainCoreUbCount = Ops::Base::CeilDiv(cCoreSplitInfo_.BlockFactor, cUbParamInfo_.MainCoreUbFactor); 
        cUbParamInfo_.MainCoreTailUbAlignFactor = cCoreSplitInfo_.AlignBlockFactor - (cUbParamInfo_.MainCoreUbCount - 1) * cUbParamInfo_.MainCoreUbAlignFactor;
        cUbParamInfo_.MainCoreTailUbFactor = cUbParamInfo_.MainCoreTailUbAlignFactor * cTransElem;
        //尾核
        cUbParamInfo_.TailCoreUbAlignFactor = (cUbParamInfo_.MainCoreUbAlignFactor >= cCoreSplitInfo_.AlignBlockTailFactor) ?  cCoreSplitInfo_.AlignBlockTailFactor : cUbParamInfo_.MainCoreUbAlignFactor;
        cUbParamInfo_.TailCoreUbFactor = cUbParamInfo_.TailCoreUbAlignFactor * cTransElem;
        cUbParamInfo_.TailCoreUbCount = Ops::Base::CeilDiv(cCoreSplitInfo_.BlockTailFactor, cUbParamInfo_.TailCoreUbFactor);
        cUbParamInfo_.TailCoreTailUbAlignFactor = cCoreSplitInfo_.AlignBlockTailFactor - (cUbParamInfo_.TailCoreUbCount - 1) * cUbParamInfo_.TailCoreUbAlignFactor;
        cUbParamInfo_.TailCoreTailUbFactor = cUbParamInfo_.TailCoreTailUbAlignFactor * cTransElem;
        
        basicInfo_.mainCoreComputeLoopCount = cUbParamInfo_.MainCoreUbCount;
        basicInfo_.tailCoreComputeLoopCount = cUbParamInfo_.TailCoreUbCount;
 
        rCoreSplitInfo_.AlignBlockFactor = basicInfo_.rAlignBlock;
        rCoreSplitInfo_.BlockFactor = basicInfo_.rAlignBlockElem;
        rCoreSplitInfo_.BlockCount = 1;
        rCoreSplitInfo_.AlignBlockTailFactor = rCoreSplitInfo_.AlignBlockFactor;
        rCoreSplitInfo_.BlockTailFactor = rCoreSplitInfo_.BlockFactor;
    }
}
 
void TransposeVCONVTiling::CalcRCNotFullLoadUbSplitInfo()
{
    basicInfo_.isRCSplit = true;
    OP_LOGD(context_->GetNodeName(), "Entering CalcRCNotFullLoadUbSplitInfo branch");
    //r分核， c分ub
    //r ub 参数
    //ubParamInfo_.moveFlag = false;
    rUbParamInfo_.MainCoreUbAlignFactor = rCoreSplitInfo_.AlignBlockFactor;
    rUbParamInfo_.MainCoreUbFactor = rCoreSplitInfo_.BlockFactor;
    rUbParamInfo_.MainCoreUbCount = 1;
    rUbParamInfo_.MainCoreTailUbAlignFactor = rUbParamInfo_.MainCoreUbAlignFactor;
    rUbParamInfo_.MainCoreTailUbFactor = rUbParamInfo_.MainCoreUbFactor;
 
    //尾核ub参数
    rUbParamInfo_.TailCoreUbAlignFactor = rCoreSplitInfo_.AlignBlockTailFactor;
    rUbParamInfo_.TailCoreUbFactor = rCoreSplitInfo_.BlockTailFactor;
    rUbParamInfo_.TailCoreUbCount = 1;
    rUbParamInfo_.TailCoreTailUbAlignFactor = rUbParamInfo_.TailCoreUbAlignFactor;
    rUbParamInfo_.TailCoreTailUbFactor = rUbParamInfo_.TailCoreUbFactor;
 
    // c 方向ub参数
    cUbParamInfo_.MainCoreUbAlignFactor = basicInfo_.availableUbSize / shapeInfo_.eleLenInBytes / rCoreSplitInfo_.BlockFactor / rTransElem;
    cUbParamInfo_.MainCoreUbFactor = cUbParamInfo_.MainCoreUbAlignFactor * cTransElem;
    cUbParamInfo_.MainCoreUbCount = Ops::Base::CeilDiv(basicInfo_.cAlignBlockElem, cUbParamInfo_.MainCoreUbFactor);
    cUbParamInfo_.MainCoreTailUbAlignFactor = basicInfo_.cAlignBlock - (cUbParamInfo_.MainCoreUbCount - 1) * cUbParamInfo_.MainCoreUbAlignFactor;
    cUbParamInfo_.MainCoreTailUbFactor = cUbParamInfo_.MainCoreTailUbAlignFactor * cTransElem;
    //尾核
    cUbParamInfo_.TailCoreUbAlignFactor = cUbParamInfo_.MainCoreUbAlignFactor;
    cUbParamInfo_.TailCoreUbFactor = cUbParamInfo_.MainCoreUbFactor;
    cUbParamInfo_.TailCoreUbCount = cUbParamInfo_.MainCoreUbCount;
    cUbParamInfo_.TailCoreTailUbAlignFactor = cUbParamInfo_.MainCoreTailUbAlignFactor;
    cUbParamInfo_.TailCoreTailUbFactor = cUbParamInfo_.MainCoreTailUbFactor;

    basicInfo_.mainCoreComputeLoopCount = cUbParamInfo_.MainCoreUbCount;
    basicInfo_.tailCoreComputeLoopCount = cUbParamInfo_.TailCoreUbCount;
 
    cCoreSplitInfo_.AlignBlockFactor = basicInfo_.cAlignBlock;
    cCoreSplitInfo_.BlockFactor = basicInfo_.cAlignBlockElem;
    cCoreSplitInfo_.BlockCount = 1;
    cCoreSplitInfo_.AlignBlockTailFactor = cCoreSplitInfo_.AlignBlockFactor;
    cCoreSplitInfo_.BlockTailFactor = cCoreSplitInfo_.BlockFactor;
}
 
 
void TransposeVCONVTiling::CalcBlockAndUbSplitInfo()
{
    if (rTransElem * basicInfo_.cAlignBlockElem * shapeInfo_.eleLenInBytes <= basicInfo_.availableUbSize) {
        //r分核
        CalcRSplitInfo();
        CalcCFullLoadRUbSplitInfo();
    } else {
        if (cTransElem * basicInfo_.rAlignBlockElem * shapeInfo_.eleLenInBytes <= basicInfo_.availableUbSize)
        {
            // r 全载，c分核，分ub
            CalcCSplitInfo();
            CalcRFullLoadCUbSplitInfo();
        } else {
            CalcRSplitInfo();
            CalcRCNotFullLoadUbSplitInfo();
        }
    }
}
 
ge::graphStatus TransposeVCONVTiling::DoTiling()
{
    //calc basic info
    CalcBasiceInfo();
    CalcBlockAndUbSplitInfo();
    
    WriteTilingData();
    PrintTilingData();
    return SetTilingKeyAndCore();
}
 
} //namespace TransposeWithVCONV
} //namespace optiling