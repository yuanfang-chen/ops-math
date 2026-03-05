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
 
 
void TransposeVCONVTiling::CalcBasiceInfo()
{
    basicInfo_.rTransElem = 16;
    basicInfo_.cTransElem = 16;
    basicInfo_.availableUbSize = platInfo_.ubSize / 2 / BUFFER_NUM;
    basicInfo_.rLen = shapeInfo_.reducedInShape[0];
    basicInfo_.cLen = shapeInfo_.reducedInShape[1];
    basicInfo_.rAlignBlock = Ops::Base::CeilDiv(basicInfo_.rLen, basicInfo_.rTransElem);
    basicInfo_.cAlignBlock = Ops::Base::CeilDiv(basicInfo_.cLen, basicInfo_.cTransElem);
    basicInfo_.rAlignBlockElem = basicInfo_.rAlignBlock * basicInfo_.rTransElem;
    basicInfo_.cAlignBlockElem = basicInfo_.cAlignBlock * basicInfo_.cTransElem;
}
 
 
void TransposeVCONVTiling::CalcRSplitInfo()
{
    //r分核之后，rBlockFactor 和
    rCoreSplitInfo_.AlignBlockFactor = Ops::Base::CeilDiv(basicInfo_.rAlignBlock, platInfo_.coreNum);
    rCoreSplitInfo_.BlockFactor = rCoreSplitInfo_.AlignBlockFactor * basicInfo_.rTransElem;
    rCoreSplitInfo_.BlockCount = Ops::Base::CeilDiv(basicInfo_.rAlignBlock, rCoreSplitInfo_.AlignBlockFactor);
    rCoreSplitInfo_.AlignBlockTailFactor = basicInfo_.rAlignBlock - (rCoreSplitInfo_.BlockCount - 1) * rCoreSplitInfo_.AlignBlockFactor;
    rCoreSplitInfo_.BlockTailFactor = rCoreSplitInfo_.AlignBlockTailFactor * basicInfo_.rTransElem;
    basicInfo_.usedCoreNum = rCoreSplitInfo_.BlockCount;
    basicInfo_.isRSplit = true;
}
 
 
void TransposeVCONVTiling::CalcCSplitInfo()
{
    //r分核之后，rBlockFactor 和
    cCoreSplitInfo_.AlignBlockFactor = Ops::Base::CeilDiv(basicInfo_.cAlignBlock, platInfo_.coreNum);
    cCoreSplitInfo_.BlockFactor = cCoreSplitInfo_.AlignBlockFactor * basicInfo_.cTransElem;
    cCoreSplitInfo_.BlockCount = Ops::Base::CeilDiv(basicInfo_.cAlignBlock, cCoreSplitInfo_.AlignBlockFactor);
    cCoreSplitInfo_.AlignBlockTailFactor = basicInfo_.cAlignBlock - (cCoreSplitInfo_.BlockCount - 1) * cCoreSplitInfo_.AlignBlockFactor;
    cCoreSplitInfo_.BlockTailFactor = cCoreSplitInfo_.AlignBlockTailFactor * basicInfo_.cTransElem;
    basicInfo_.usedCoreNum = cCoreSplitInfo_.BlockCount;
    //basicInfo_.isCSplit = true;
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
    tiling_.set_rTransElem(basicInfo_.rTransElem);
    tiling_.set_cTransElem(basicInfo_.cTransElem);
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
    // tiling_.set_rAlignBlockFactor(rCoreSplitInfo_.AlignBlockFactor);
    // tiling_.set_rBlockFactor(rCoreSplitInfo_.BlockFactor);
    // tiling_.set_rBlockCount(rCoreSplitInfo_.BlockCount);
    // tiling_.set_rAlignBlockTailFactor(rCoreSplitInfo_.AlignBlockTailFactor);
    // tiling_.set_rBlockTailFactor(rCoreSplitInfo_.BlockTailFactor);
    // tiling_.set_cAlignBlockFactor(cCoreSplitInfo_.AlignBlockFactor);
    // tiling_.set_cBlockFactor(cCoreSplitInfo_.BlockFactor);
    // tiling_.set_cBlockCount(cCoreSplitInfo_.BlockCount);
    // tiling_.set_cAlignBlockTailFactor(cCoreSplitInfo_.AlignBlockTailFactor);
    // tiling_.set_cBlockTailFactor(cCoreSplitInfo_.BlockTailFactor);
    // tiling_.set_rMainCoreUbAlignFactor(rUbParamInfo_.MainCoreUbAlignFactor); //主核数处理的rAlignBlockFactor内r 方向的block 个数，ub能放下的r方向的block个数
    // tiling_.set_rMainCoreUbFactor(rUbParamInfo_.MainCoreUbFactor);//主核数处理的rAlignBlockFactor内r的长度，ub能放下的r的长度
    // tiling_.set_rMainCoreUbCount(rUbParamInfo_.MainCoreUbCount); //主核处理的数据切分的ub 块数，主核处理的rBlockFactor 要分几次ub
    // tiling_.set_rMainCoreTailUbAlignFactor(rUbParamInfo_.MainCoreTailUbAlignFactor);// 主核 最后一次ub处理的rAlignBlockFactor内的block个数
    // tiling_.set_rMainCoreTailUbFactor(rUbParamInfo_.MainCoreTailUbFactor);//主核 最后一次ub处理的rAlignBlockFactor内的rtiling_.set_
    // tiling_.set_rTailCoreUbAlignFactor(rUbParamInfo_.TailCoreUbAlignFactor); //尾核数处理的rAlignBlockTailFactor内r 方向的block 个数，ub能放下的r方向的block个数
    // tiling_.set_rTailCoreUbFactor(rUbParamInfo_.TailCoreUbFactor); //尾核数处理的rAlignBlockTailFactor内r 的长度，ub能放下的r的长度
    // tiling_.set_rTailCoreUbCount(rUbParamInfo_.TailCoreUbCount); //尾核处理的数据切分的ub 块数，主核处理的rBlockTailFactor要分几次ub
    // tiling_.set_rTailCoreTailUbAlignFactor(rUbParamInfo_.TailCoreTailUbAlignFactor);// 尾核 最后一次ub处理的rAlignBlockTailFactor内的block个数
    // tiling_.set_rTailCoreTailUbFactor(rUbParamInfo_.TailCoreTailUbFactor);// 尾核 最后一次ub处理的rAlignBlockTailFacttiling_.set_
    // tiling_.set_cMainCoreUbAlignFactor(cUbParamInfo_.MainCoreUbAlignFactor); //主核数处理的cAlignBlockFactor内c 方向的block 个数，ub能放下的c方向的block个数
    // tiling_.set_cMainCoreUbFactor(cUbParamInfo_.MainCoreUbFactor);//主核数处理的cAlignBlockFactor内r的长度，ub能放下的c的长度
    // tiling_.set_cMainCoreUbCount(cUbParamInfo_.MainCoreUbCount); //主核处理的数据切分的ub 块数，主核处理的cBlockFactor 要分几次ub
    // tiling_.set_cMainCoreTailUbAlignFactor(cUbParamInfo_.MainCoreTailUbAlignFactor);// 主核 最后一次ub处理的cAlignBlockFactor内的block个数
    // tiling_.set_cMainCoreTailUbFactor(cUbParamInfo_.MainCoreTailUbFactor);//主核 最后一次ub处理的cAlignBlockFactor内的ctiling_.set_
    // tiling_.set_cTailCoreUbAlignFactor(cUbParamInfo_.TailCoreUbAlignFactor); //尾核数处理的cAlignBlockTailFactor内c方向的block 个数，ub能放下的c方向的block个数
    // tiling_.set_cTailCoreUbFactor(cUbParamInfo_.TailCoreUbFactor); //尾核数处理的cAlignBlockTailFactor内c 的长度，ub能放下的 c的长度
    // tiling_.set_cTailCoreUbCount(cUbParamInfo_.TailCoreUbCount); //尾核处理的数据切分的ub 块数，主核处理的cBlockTailFactor要分几次ub
    // tiling_.set_cTailCoreTailUbAlignFactor(cUbParamInfo_.TailCoreTailUbAlignFactor);// 尾核 最后一次ub处理的cAlignBlockTailFactor内的block个数
    // tiling_.set_cTailCoreTailUbFactor(cUbParamInfo_.TailCoreTailUbFactor);// 尾核 最后一次ub处理的cAlignBlockTailFactor内的c的长度
 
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
        basicInfo_.tailCoreComputeLoopCount, basicInfo_.rLen, basicInfo_.cLen, basicInfo_.rTransElem,
        basicInfo_.cTransElem, basicInfo_.rAlignBlock, basicInfo_.cAlignBlock, basicInfo_.rAlignBlockElem,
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
    tilingKey_ = static_cast<uint64_t>(SplitMode::VCONV_TRANSPOSE_10007);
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
 
        //kernel侧需要的tiling参数 ub 全载 情况下
        // 主核 转置的 r方向的长度rMainCoreUbFactor， rMainCoreTailUbFactor = 0， c方向长度cMainCoreUbFactor， cMainCoreTailUbFactor = 0
        // 尾核 转置的 r方向的长度rTailCoreUbFactor， rTailCoreTailUbFactor = 0， c方向长度cTailCoreUbFactor， cTailCoreTailUbFactor = 0
        // compute 循环次数 主核 computeLoopCount = rUbParamInfo_.MainCoreUbCount = 1; 尾核computeLoopCount = rUbParamInfo_.MainCoreUbCount = 1;
        // 转置repeattimes 根据 ub内的r 和c 谁长 按谁转置，根据转置方向具体计算
        // convTime 
        // 由于 r, c 不一定是 16 对齐，搬出的时候 要注意偏移
    } else {
        // r 不能ub全载， ub能容纳多少 r方向的长度
        //主核ub参数
        OP_LOGD(context_->GetNodeName(), "Entering CalcCFullLoadRUbSplitInfo else branch");
        rUbParamInfo_.MainCoreUbAlignFactor = basicInfo_.availableUbSize / shapeInfo_.eleLenInBytes / basicInfo_.cAlignBlockElem / basicInfo_.rTransElem;
        rUbParamInfo_.MainCoreUbFactor = rUbParamInfo_.MainCoreUbAlignFactor * basicInfo_.rTransElem;
        rUbParamInfo_.MainCoreUbCount = Ops::Base::CeilDiv(rCoreSplitInfo_.BlockFactor, rUbParamInfo_.MainCoreUbFactor);
        rUbParamInfo_.MainCoreTailUbAlignFactor = rCoreSplitInfo_.AlignBlockFactor - (rUbParamInfo_.MainCoreUbCount - 1) * rUbParamInfo_.MainCoreUbAlignFactor;
        rUbParamInfo_.MainCoreTailUbFactor = rUbParamInfo_.MainCoreTailUbAlignFactor * basicInfo_.rTransElem;
    
        //尾核ub参数
        //尾核要处理的block 数rCoreSplitInfo_.AlignBlockTailFactor
        // 如果尾核处理的 r方向 block 数小于ub 能容纳的block数，那么尾核处理的block 就是rUbParamInfo_.TailCoreUbAlignFactor = rCoreSplitInfo_.AlignBlockTailFactor
        // 否则尾核处理的block 还要继续分ub, ,同样计算子ub能容纳的 block数，rUbParamInfo_.TailCoreUbAlignFactor = rUbParamInfo_.MainCoreUbAlignFactor
        rUbParamInfo_.TailCoreUbAlignFactor = (rUbParamInfo_.MainCoreUbAlignFactor >= rCoreSplitInfo_.AlignBlockTailFactor) ? rCoreSplitInfo_.AlignBlockTailFactor : rUbParamInfo_.MainCoreUbAlignFactor;
        rUbParamInfo_.TailCoreUbFactor = rUbParamInfo_.TailCoreUbAlignFactor * basicInfo_.rTransElem;
        rUbParamInfo_.TailCoreUbCount = Ops::Base::CeilDiv(rCoreSplitInfo_.BlockTailFactor, rUbParamInfo_.TailCoreUbFactor);
        rUbParamInfo_.TailCoreTailUbAlignFactor = rCoreSplitInfo_.AlignBlockTailFactor - (rUbParamInfo_.TailCoreUbCount - 1) * rUbParamInfo_.TailCoreUbAlignFactor;
        rUbParamInfo_.TailCoreTailUbFactor = rUbParamInfo_.TailCoreTailUbAlignFactor * basicInfo_.rTransElem;
 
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
        //kernel侧需要的tiling参数 ub 全载 情况下
        // 主核 转置的 r方向的长度rMainCoreUbFactor， rMainCoreTailUbFactor， c方向长度cMainCoreUbFactor， cMainCoreTailUbFactor = 0
        // 尾核 转置的 r方向的长度rTailCoreUbFactor， rTailCoreTailUbFactor， c方向长度cTailCoreUbFactor， cTailCoreTailUbFactor = 0
        // compute 循环次数 主核computeLoopCount = rUbParamInfo_.MainCoreUbCount; 尾核computeLoopCount = rUbParamInfo_.TailCoreUbCount;
        // 转置repeattimes 根据 ub内的r 和c 谁长 按谁转置，根据转置方向具体计算
        // 由于 r, c 不一定是 16 对齐，搬出的时候 要注意偏移
        //
    }
}
 
void TransposeVCONVTiling::CalcRFullLoadCUbSplitInfo()
{
    //ubParamInfo_.moveFlag = false;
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
 
        //kernel侧需要的tiling参数 ub 全载 情况下
        // 主核 转置的 r方向的长度rMainCoreUbFactor， rMainCoreTailUbFactor = 0， c方向长度cMainCoreUbFactor， cMainCoreTailUbFactor = 0
        // 尾核 转置的 r方向的长度rTailCoreUbFactor， rTailCoreTailUbFactor = 0， c方向长度cTailCoreUbFactor， cTailCoreTailUbFactor = 0
        // compute 循环次数 主核 computeLoopCount = rUbParamInfo_.MainCoreUbCount = 1; 尾核computeLoopCount = rUbParamInfo_.MainCoreUbCount = 1;
        // 转置repeattimes 根据 ub内的r 和c 谁长 按谁转置，根据转置方向具体计算
        // 由于 r, c 不一定是 16 对齐，搬出的时候 要注意偏移
 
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
        cUbParamInfo_.MainCoreUbAlignFactor = basicInfo_.availableUbSize / shapeInfo_.eleLenInBytes / basicInfo_.rAlignBlockElem / basicInfo_.cTransElem;
        cUbParamInfo_.MainCoreUbFactor = cUbParamInfo_.MainCoreUbAlignFactor * basicInfo_.cTransElem;
        cUbParamInfo_.MainCoreUbCount = Ops::Base::CeilDiv(cCoreSplitInfo_.BlockFactor, cUbParamInfo_.MainCoreUbFactor); 
        cUbParamInfo_.MainCoreTailUbAlignFactor = cCoreSplitInfo_.AlignBlockFactor - (cUbParamInfo_.MainCoreUbCount - 1) * cUbParamInfo_.MainCoreUbAlignFactor;
        cUbParamInfo_.MainCoreTailUbFactor = cUbParamInfo_.MainCoreTailUbAlignFactor * basicInfo_.cTransElem;
        //尾核
        cUbParamInfo_.TailCoreUbAlignFactor = (cUbParamInfo_.MainCoreUbAlignFactor >= cCoreSplitInfo_.AlignBlockTailFactor) ?  cCoreSplitInfo_.AlignBlockTailFactor : cUbParamInfo_.MainCoreUbAlignFactor;
        cUbParamInfo_.TailCoreUbFactor = cUbParamInfo_.TailCoreUbAlignFactor * basicInfo_.cTransElem;
        cUbParamInfo_.TailCoreUbCount = Ops::Base::CeilDiv(cCoreSplitInfo_.BlockTailFactor, cUbParamInfo_.TailCoreUbFactor);
        cUbParamInfo_.TailCoreTailUbAlignFactor = cCoreSplitInfo_.AlignBlockTailFactor - (cUbParamInfo_.TailCoreUbCount - 1) * cUbParamInfo_.TailCoreUbAlignFactor;
        cUbParamInfo_.TailCoreTailUbFactor = cUbParamInfo_.TailCoreTailUbAlignFactor * basicInfo_.cTransElem;
        
        basicInfo_.mainCoreComputeLoopCount = cUbParamInfo_.MainCoreUbCount;
        basicInfo_.tailCoreComputeLoopCount = cUbParamInfo_.TailCoreUbCount;
 
        rCoreSplitInfo_.AlignBlockFactor = basicInfo_.rAlignBlock;
        rCoreSplitInfo_.BlockFactor = basicInfo_.rAlignBlockElem;
        rCoreSplitInfo_.BlockCount = 1;
        rCoreSplitInfo_.AlignBlockTailFactor = rCoreSplitInfo_.AlignBlockFactor;
        rCoreSplitInfo_.BlockTailFactor = rCoreSplitInfo_.BlockFactor;
        //kernel侧需要的tiling参数 ub 全载 情况下
        // 主核 转置的 r方向的长度rMainCoreUbFactor， rMainCoreTailUbFactor = 0， c方向长度cMainCoreUbFactor， cMainCoreTailUbFactor
        // 尾核 转置的 r方向的长度rTailCoreUbFactor， rTailCoreTailUbFactor = 0， c方向长度cTailCoreUbFactor， cTailCoreTailUbFactor
        // compute 循环次数 主核 computeLoopCount = cUbParamInfo_.MainCoreUbCount; 尾核computeLoopCount = cUbParamInfo_.TailCoreUbCount;
        // 转置repeattimes 根据 ub内的r 和c 谁长 按谁转置，根据转置方向具体计算
        // 由于 r, c 不一定是 16 对齐，搬出的时候 要注意偏移
        //核数
 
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
    cUbParamInfo_.MainCoreUbAlignFactor = basicInfo_.availableUbSize / shapeInfo_.eleLenInBytes / rCoreSplitInfo_.BlockFactor / basicInfo_.rTransElem;
    cUbParamInfo_.MainCoreUbFactor = cUbParamInfo_.MainCoreUbAlignFactor * basicInfo_.cTransElem;
    cUbParamInfo_.MainCoreUbCount = Ops::Base::CeilDiv(basicInfo_.cAlignBlockElem, cUbParamInfo_.MainCoreUbFactor);
    cUbParamInfo_.MainCoreTailUbAlignFactor = basicInfo_.cAlignBlock - (cUbParamInfo_.MainCoreUbCount - 1) * cUbParamInfo_.MainCoreUbAlignFactor;
    cUbParamInfo_.MainCoreTailUbFactor = cUbParamInfo_.MainCoreTailUbAlignFactor * basicInfo_.cTransElem;
    //尾核
    // cUbParamInfo_.TailCoreUbAlignFactor = basicInfo_.availableUbSize / shapeInfo_.eleLenInBytes / rCoreSplitInfo_.BlockTailFactor / basicInfo_.rTransElem;
    // cUbParamInfo_.TailCoreUbFactor = cUbParamInfo_.TailCoreUbAlignFactor * basicInfo_.cTransElem;
    // cUbParamInfo_.TailCoreUbCount = Ops::Base::CeilDiv(basicInfo_.cAlignBlockElem, cUbParamInfo_.TailCoreUbFactor);;
    // cUbParamInfo_.TailCoreTailUbAlignFactor = basicInfo_.cAlignBlock - (cUbParamInfo_.TailCoreUbCount - 1) * cUbParamInfo_.TailCoreUbAlignFactor;
    // cUbParamInfo_.TailCoreTailUbFactor = cUbParamInfo_.TailCoreTailUbAlignFactor * basicInfo_.cTransElem;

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
    if (basicInfo_.rTransElem * basicInfo_.cAlignBlockElem * shapeInfo_.eleLenInBytes <= basicInfo_.availableUbSize) {
        //r分核
        CalcRSplitInfo();
        CalcCFullLoadRUbSplitInfo();
    } else {
        if (basicInfo_.cTransElem * basicInfo_.rAlignBlockElem * shapeInfo_.eleLenInBytes <= basicInfo_.availableUbSize)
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