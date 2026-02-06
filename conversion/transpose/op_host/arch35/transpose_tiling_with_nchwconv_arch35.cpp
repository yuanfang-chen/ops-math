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
    bool is2Dim = shapeInfo_.dim == 2;
    basicInfo_.nLen = is2Dim ? 1 : shapeInfo_.reducedInShape[0];
    basicInfo_.rLen = is2Dim ? shapeInfo_.reducedInShape[0] : shapeInfo_.reducedInShape[1];
    basicInfo_.cLen = is2Dim ? shapeInfo_.reducedInShape[1] : shapeInfo_.reducedInShape[2];
    basicInfo_.rAlignBlock = Ops::Base::CeilDiv(basicInfo_.rLen, basicInfo_.rTransElem);
    basicInfo_.cAlignBlock = Ops::Base::CeilDiv(basicInfo_.cLen, basicInfo_.cTransElem);
    basicInfo_.rAlignBlockElem = basicInfo_.rAlignBlock * basicInfo_.rTransElem;
    basicInfo_.cAlignBlockElem = basicInfo_.cAlignBlock * basicInfo_.cTransElem;
}


void TransposeVCONVTiling::CalcRSplitInfo()
{
    //r分核之后，rBlockFactor 和
    coreSplitInfo_.rAlignBlockFactor = Ops::Base::CeilDiv(basicInfo_.rAlignBlock, platInfo_.coreNum);
    coreSplitInfo_.rBlockFactor = coreSplitInfo_.rAlignBlockFactor * basicInfo_.rTransElem;
    coreSplitInfo_.rBlockCount = Ops::Base::CeilDiv(basicInfo_.rAlignBlock, coreSplitInfo_.rAlignBlockFactor);
    coreSplitInfo_.rAlignBlockTailFactor = basicInfo_.rAlignBlock - (coreSplitInfo_.rBlockCount - 1) * coreSplitInfo_.rAlignBlockFactor;
    coreSplitInfo_.rBlockTailFactor = coreSplitInfo_.rAlignBlockTailFactor * basicInfo_.rTransElem;
    basicInfo_.usedCoreNum = coreSplitInfo_.rBlockCount;
    basicInfo_.isRSplit = true;
}


void TransposeVCONVTiling::CalcCSplitInfo()
{
    //r分核之后，rBlockFactor 和
    coreSplitInfo_.cAlignBlockFactor = Ops::Base::CeilDiv(basicInfo_.cAlignBlock, platInfo_.coreNum);
    coreSplitInfo_.cBlockFactor = coreSplitInfo_.cAlignBlockFactor * basicInfo_.cTransElem;
    coreSplitInfo_.cBlockCount = Ops::Base::CeilDiv(basicInfo_.cAlignBlock, coreSplitInfo_.cAlignBlockFactor);
    coreSplitInfo_.cAlignBlockTailFactor = basicInfo_.cAlignBlock - (coreSplitInfo_.cBlockCount - 1) * coreSplitInfo_.cAlignBlockFactor;
    coreSplitInfo_.cBlockTailFactor = coreSplitInfo_.cAlignBlockTailFactor * basicInfo_.cTransElem;
    basicInfo_.usedCoreNum = coreSplitInfo_.cBlockCount;
    basicInfo_.isCSplit = true;
}
 
void TransposeVCONVTiling::WriteTilingData()
{
    tiling_.set_availableUbSize(basicInfo_.availableUbSize);
    tiling_.set_usedCoreNum(basicInfo_.usedCoreNum);
    tiling_.set_mainCoreComputeLoopCount(basicInfo_.mainCoreComputeLoopCount);
    tiling_.set_tailCoreComputeLoopCount(basicInfo_.tailCoreComputeLoopCount);
    tiling_.set_nLen(basicInfo_.nLen);
    tiling_.set_rLen(basicInfo_.rLen);
    tiling_.set_cLen(basicInfo_.cLen);
    tiling_.set_rTransElem(basicInfo_.rTransElem);
    tiling_.set_cTransElem(basicInfo_.cTransElem);
    tiling_.set_rAlignBlock(basicInfo_.rAlignBlock);
    tiling_.set_cAlignBlock(basicInfo_.cAlignBlock);
    tiling_.set_rAlignBlockElem(basicInfo_.rAlignBlockElem);
    tiling_.set_cAlignBlockElem(basicInfo_.cAlignBlockElem);
    tiling_.set_isRSplit(basicInfo_.isRSplit);
    tiling_.set_isCSplit(basicInfo_.isCSplit);
    tiling_.set_isRCSplit(basicInfo_.isRCSplit);
    tiling_.set_isNSplit(basicInfo_.isNSplit);
    tiling_.set_isNRSplit(basicInfo_.isNRSplit);
    tiling_.set_nBlockFactor(coreSplitInfo_.nBlockFactor);
    tiling_.set_nBlockTailFactor(coreSplitInfo_.nBlockTailFactor);
    tiling_.set_wholeBlockDim(coreSplitInfo_.wholeBlockDim);
    tiling_.set_tailBlockDim(coreSplitInfo_.tailBlockDim);
    tiling_.set_rAlignBlockFactor(coreSplitInfo_.rAlignBlockFactor);
    tiling_.set_rBlockFactor(coreSplitInfo_.rBlockFactor);
    tiling_.set_rBlockCount(coreSplitInfo_.rBlockCount);
    tiling_.set_rAlignBlockTailFactor(coreSplitInfo_.rAlignBlockTailFactor);
    tiling_.set_rBlockTailFactor(coreSplitInfo_.rBlockTailFactor);
    tiling_.set_cAlignBlockFactor(coreSplitInfo_.cAlignBlockFactor);
    tiling_.set_cBlockFactor(coreSplitInfo_.cBlockFactor);
    tiling_.set_cBlockCount(coreSplitInfo_.cBlockCount);
    tiling_.set_cAlignBlockTailFactor(coreSplitInfo_.cAlignBlockTailFactor);
    tiling_.set_cBlockTailFactor(coreSplitInfo_.cBlockTailFactor);
    tiling_.set_nrAlignBlockFactor(coreSplitInfo_.nrAlignBlockFactor);
    tiling_.set_nrBlockFactor(coreSplitInfo_.nrBlockFactor);
    tiling_.set_nrBlockCount(coreSplitInfo_.nrBlockCount);
    tiling_.set_nrAlignBlockTailFactor(coreSplitInfo_.nrAlignBlockTailFactor);
    tiling_.set_nrBlockTailFactor(coreSplitInfo_.nrBlockTailFactor);
    tiling_.set_rMainCoreUbAlignFactor(ubParamInfo_.rMainCoreUbAlignFactor); //主核数处理的rAlignBlockFactor内r 方向的block 个数，ub能放下的r方向的block个数
    tiling_.set_rMainCoreUbFactor(ubParamInfo_.rMainCoreUbFactor);//主核数处理的rAlignBlockFactor内r的长度，ub能放下的r的长度
    tiling_.set_rMainCoreUbCount(ubParamInfo_.rMainCoreUbCount); //主核处理的数据切分的ub 块数，主核处理的rBlockFactor 要分几次ub
    tiling_.set_rMainCoreTailUbAlignFactor(ubParamInfo_.rMainCoreTailUbAlignFactor);// 主核 最后一次ub处理的rAlignBlockFactor内的block个数
    tiling_.set_rMainCoreTailUbFactor(ubParamInfo_.rMainCoreTailUbFactor);//主核 最后一次ub处理的rAlignBlockFactor内的rtiling_.set_
    tiling_.set_rTailCoreUbAlignFactor(ubParamInfo_.rTailCoreUbAlignFactor); //尾核数处理的rAlignBlockTailFactor内r 方向的block 个数，ub能放下的r方向的block个数
    tiling_.set_rTailCoreUbFactor(ubParamInfo_.rTailCoreUbFactor); //尾核数处理的rAlignBlockTailFactor内r 的长度，ub能放下的r的长度
    tiling_.set_rTailCoreUbCount(ubParamInfo_.rTailCoreUbCount); //尾核处理的数据切分的ub 块数，主核处理的rBlockTailFactor要分几次ub
    tiling_.set_rTailCoreTailUbAlignFactor(ubParamInfo_.rTailCoreTailUbAlignFactor);// 尾核 最后一次ub处理的rAlignBlockTailFactor内的block个数
    tiling_.set_rTailCoreTailUbFactor(ubParamInfo_.rTailCoreTailUbFactor);// 尾核 最后一次ub处理的rAlignBlockTailFacttiling_.set_
    tiling_.set_cMainCoreUbAlignFactor(ubParamInfo_.cMainCoreUbAlignFactor); //主核数处理的cAlignBlockFactor内c 方向的block 个数，ub能放下的c方向的block个数
    tiling_.set_cMainCoreUbFactor(ubParamInfo_.cMainCoreUbFactor);//主核数处理的cAlignBlockFactor内r的长度，ub能放下的c的长度
    tiling_.set_cMainCoreUbCount(ubParamInfo_.cMainCoreUbCount); //主核处理的数据切分的ub 块数，主核处理的cBlockFactor 要分几次ub
    tiling_.set_cMainCoreTailUbAlignFactor(ubParamInfo_.cMainCoreTailUbAlignFactor);// 主核 最后一次ub处理的cAlignBlockFactor内的block个数
    tiling_.set_cMainCoreTailUbFactor(ubParamInfo_.cMainCoreTailUbFactor);//主核 最后一次ub处理的cAlignBlockFactor内的ctiling_.set_
    tiling_.set_cTailCoreUbAlignFactor(ubParamInfo_.cTailCoreUbAlignFactor); //尾核数处理的cAlignBlockTailFactor内c方向的block 个数，ub能放下的c方向的block个数
    tiling_.set_cTailCoreUbFactor(ubParamInfo_.cTailCoreUbFactor); //尾核数处理的cAlignBlockTailFactor内c 的长度，ub能放下的 c的长度
    tiling_.set_cTailCoreUbCount(ubParamInfo_.cTailCoreUbCount); //尾核处理的数据切分的ub 块数，主核处理的cBlockTailFactor要分几次ub
    tiling_.set_cTailCoreTailUbAlignFactor(ubParamInfo_.cTailCoreTailUbAlignFactor);// 尾核 最后一次ub处理的cAlignBlockTailFactor内的block个数
    tiling_.set_cTailCoreTailUbFactor(ubParamInfo_.cTailCoreTailUbFactor);// 尾核 最后一次ub处理的cAlignBlockTailFactor内的c的长度
    tiling_.set_moveFlag(ubParamInfo_.moveFlag);
 
    tiling_.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(tiling_.GetDataSize());
}
 
void TransposeVCONVTiling::PrintTilingData()
{
    OP_LOGD(context_->GetNodeName(), "Entering PrintTilingData.");
    OP_LOGD(
        context_->GetNodeName(),
        "tilingData is\
        availableUbSize: %d, \
        usedCoreNum: %d, \
        mainCoreComputeLoopCount: %d, \
        tailCoreComputeLoopCount: %d, \
        nLen: %d, \
        rLen: %d, \
        cLen: %d, \
        rTransElem: %d, \
        cTransElem: %d, \
        rAlignBlock: %d, \
        cAlignBlock: %d, \
        rAlignBlockElem: %d, \
        cAlignBlockElem: %d, \
        moveFlag: %d, \
        isRSplit: %d, \
        isCSplit: %d, \
        isRCSplit: %d, \
        isNSplit: %d, \
        isNRSplit: %d",
        basicInfo_.availableUbSize,
        basicInfo_.usedCoreNum,
        basicInfo_.mainCoreComputeLoopCount,
        basicInfo_.tailCoreComputeLoopCount,
        basicInfo_.nLen,
        basicInfo_.rLen,
        basicInfo_.cLen,
        basicInfo_.rTransElem,
        basicInfo_.cTransElem,
        basicInfo_.rAlignBlock,
        basicInfo_.cAlignBlock,
        basicInfo_.rAlignBlockElem,
        basicInfo_.cAlignBlockElem,
        ubParamInfo_.moveFlag,
        basicInfo_.isRSplit,
        basicInfo_.isCSplit,
        basicInfo_.isRCSplit,
        basicInfo_.isNSplit,
        basicInfo_.isNRSplit
        );
    OP_LOGD(
        context_->GetNodeName(),
        "core split info is:\
        rAlignBlockFactor: %d, \
        rBlockFactor: %d, \
        rBlockCount: %d, \
        rAlignBlockTailFactor: %d, \
        rBlockTailFactor: %d, \
        cAlignBlockFactor: %d, \
        cBlockFactor: %d, \
        cBlockCount: %d, \
        cAlignBlockTailFactor: %d, \
        cBlockTailFactor: %d, \
        nrAlignBlockFactor: %d, \
        nrBlockFactor: %d, \
        nrBlockCount: %d, \
        nrAlignBlockTailFactor: %d, \
        nrBlockTailFactor: %d, \
        nBlockFactor: %d, \
        nBlockTailFactor: %d, \
        wholeBlockDim: %d, \
        tailBlockDim: %d",
        coreSplitInfo_.rAlignBlockFactor,
        coreSplitInfo_.rBlockFactor,
        coreSplitInfo_.rBlockCount,
        coreSplitInfo_.rAlignBlockTailFactor,
        coreSplitInfo_.rBlockTailFactor,
        coreSplitInfo_.cAlignBlockFactor,
        coreSplitInfo_.cBlockFactor,
        coreSplitInfo_.cBlockCount,
        coreSplitInfo_.cAlignBlockTailFactor,
        coreSplitInfo_.cBlockTailFactor,
        coreSplitInfo_.nrAlignBlockFactor,
        coreSplitInfo_.nrBlockFactor,
        coreSplitInfo_.nrBlockCount,
        coreSplitInfo_.nrAlignBlockTailFactor,
        coreSplitInfo_.nrBlockTailFactor,
        coreSplitInfo_.nBlockFactor,
        coreSplitInfo_.nBlockTailFactor,
        coreSplitInfo_.wholeBlockDim,
        coreSplitInfo_.tailBlockDim
        );
    OP_LOGD(
        context_->GetNodeName(),
        "r ub params info is :\
        rMainCoreUbAlignFactor: %d, \
        rMainCoreUbFactor: %d, \
        rMainCoreUbCount: %d, \
        rMainCoreTailUbAlignFactor: %d, \
        rMainCoreTailUbFactor: %d, \
        rTailCoreUbAlignFactor: %d, \
        rTailCoreUbFactor: %d, \
        rTailCoreUbCount: %d, \
        rTailCoreTailUbAlignFactor: %d, \
        rTailCoreTailUbFactor: %d", 
        ubParamInfo_.rMainCoreUbAlignFactor,
        ubParamInfo_.rMainCoreUbFactor,
        ubParamInfo_.rMainCoreUbCount,
        ubParamInfo_.rMainCoreTailUbAlignFactor,
        ubParamInfo_.rMainCoreTailUbFactor,
        ubParamInfo_.rTailCoreUbAlignFactor,
        ubParamInfo_.rTailCoreUbFactor,
        ubParamInfo_.rTailCoreUbCount,
        ubParamInfo_.rTailCoreTailUbAlignFactor,
        ubParamInfo_.rTailCoreTailUbFactor);
    OP_LOGD(
        context_->GetNodeName(),
        "c ub params info is :\
        cMainCoreUbAlignFactor: %d, \
        cMainCoreUbFactor: %d, \
        cMainCoreUbCount: %d, \
        cMainCoreTailUbAlignFactor: %d, \
        cMainCoreTailUbFactor: %d, \
        cTailCoreUbAlignFactor: %d, \
        cTailCoreUbFactor: %d, \
        cTailCoreUbCount: %d, \
        cTailCoreTailUbAlignFactor: %d, \
        cTailCoreTailUbFactor: %d",
        ubParamInfo_.cMainCoreUbAlignFactor,
        ubParamInfo_.cMainCoreUbFactor,
        ubParamInfo_.cMainCoreUbCount,
        ubParamInfo_.cMainCoreTailUbAlignFactor,
        ubParamInfo_.cMainCoreTailUbFactor,
        ubParamInfo_.cTailCoreUbAlignFactor,
        ubParamInfo_.cTailCoreUbFactor,
        ubParamInfo_.cTailCoreUbCount,
        ubParamInfo_.cTailCoreTailUbAlignFactor,
        ubParamInfo_.cTailCoreTailUbFactor);
}
 
ge::graphStatus TransposeVCONVTiling::SetTilingKeyAndCore()
{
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
    ubParamInfo_.moveFlag = true;
    if (coreSplitInfo_.rBlockFactor * basicInfo_.cAlignBlockElem * shapeInfo_.eleLenInBytes <= basicInfo_.availableUbSize)
    {
        // ub全载
        // r 方向
        //主核ub参数
        OP_LOGD(context_->GetNodeName(), "Entering CalcCFullLoadRUbSplitInfo if branch");
        ubParamInfo_.rMainCoreUbAlignFactor = coreSplitInfo_.rAlignBlockFactor;
        ubParamInfo_.rMainCoreUbFactor = coreSplitInfo_.rBlockFactor;
        ubParamInfo_.rMainCoreUbCount = 1;
        ubParamInfo_.rMainCoreTailUbAlignFactor = ubParamInfo_.rMainCoreUbAlignFactor;
        ubParamInfo_.rMainCoreTailUbFactor = ubParamInfo_.rMainCoreUbFactor;
 
        //尾核ub参数
        ubParamInfo_.rTailCoreUbAlignFactor = coreSplitInfo_.rAlignBlockTailFactor;
        ubParamInfo_.rTailCoreUbFactor = coreSplitInfo_.rBlockTailFactor;
        ubParamInfo_.rTailCoreUbCount = 1;
        ubParamInfo_.rTailCoreTailUbAlignFactor = ubParamInfo_.rTailCoreUbAlignFactor;
        ubParamInfo_.rTailCoreTailUbFactor = ubParamInfo_.rTailCoreUbFactor;
 
        // c 方向ub参数
        ubParamInfo_.cMainCoreUbAlignFactor = basicInfo_.cAlignBlock;
        ubParamInfo_.cMainCoreUbFactor = basicInfo_.cAlignBlockElem;
        ubParamInfo_.cMainCoreUbCount = 1; 
        ubParamInfo_.cMainCoreTailUbAlignFactor = ubParamInfo_.cMainCoreUbAlignFactor;
        ubParamInfo_.cMainCoreTailUbFactor = ubParamInfo_.cMainCoreUbFactor;
        //尾核
        ubParamInfo_.cTailCoreUbAlignFactor = basicInfo_.cAlignBlock;
        ubParamInfo_.cTailCoreUbFactor = basicInfo_.cAlignBlockElem;
        ubParamInfo_.cTailCoreUbCount = 1;
        ubParamInfo_.cTailCoreTailUbAlignFactor = ubParamInfo_.cTailCoreUbAlignFactor;
        ubParamInfo_.cTailCoreTailUbFactor = ubParamInfo_.cTailCoreUbFactor;
        basicInfo_.mainCoreComputeLoopCount = 1;
        basicInfo_.tailCoreComputeLoopCount = 1;

        coreSplitInfo_.cAlignBlockFactor = basicInfo_.cAlignBlock;
        coreSplitInfo_.cBlockFactor = basicInfo_.cAlignBlockElem;
        coreSplitInfo_.cBlockCount = 1;
        coreSplitInfo_.cAlignBlockTailFactor = coreSplitInfo_.cAlignBlockFactor;
        coreSplitInfo_.cBlockTailFactor = coreSplitInfo_.cBlockFactor;
 
        //kernel侧需要的tiling参数 ub 全载 情况下
        // 主核 转置的 r方向的长度rMainCoreUbFactor， rMainCoreTailUbFactor = 0， c方向长度cMainCoreUbFactor， cMainCoreTailUbFactor = 0
        // 尾核 转置的 r方向的长度rTailCoreUbFactor， rTailCoreTailUbFactor = 0， c方向长度cTailCoreUbFactor， cTailCoreTailUbFactor = 0
        // compute 循环次数 主核 computeLoopCount = ubParamInfo_.rMainCoreUbCount = 1; 尾核computeLoopCount = ubParamInfo_.rMainCoreUbCount = 1;
        // 转置repeattimes 根据 ub内的r 和c 谁长 按谁转置，根据转置方向具体计算
        // convTime 
        // 由于 r, c 不一定是 16 对齐，搬出的时候 要注意偏移
    } else {
        // r 不能ub全载， ub能容纳多少 r方向的长度
        //主核ub参数
        OP_LOGD(context_->GetNodeName(), "Entering CalcCFullLoadRUbSplitInfo else branch");
        ubParamInfo_.rMainCoreUbAlignFactor = basicInfo_.availableUbSize / shapeInfo_.eleLenInBytes / basicInfo_.cAlignBlockElem / basicInfo_.rTransElem;
        ubParamInfo_.rMainCoreUbFactor = ubParamInfo_.rMainCoreUbAlignFactor * basicInfo_.rTransElem;
        ubParamInfo_.rMainCoreUbCount = Ops::Base::CeilDiv(coreSplitInfo_.rBlockFactor, ubParamInfo_.rMainCoreUbFactor);
        ubParamInfo_.rMainCoreTailUbAlignFactor = coreSplitInfo_.rAlignBlockFactor - (ubParamInfo_.rMainCoreUbCount - 1) * ubParamInfo_.rMainCoreUbAlignFactor;
        ubParamInfo_.rMainCoreTailUbFactor = ubParamInfo_.rMainCoreTailUbAlignFactor * basicInfo_.rTransElem;
    
        //尾核ub参数
        //尾核要处理的block 数coreSplitInfo_.rAlignBlockTailFactor
        // 如果尾核处理的 r方向 block 数小于ub 能容纳的block数，那么尾核处理的block 就是ubParamInfo_.rTailCoreUbAlignFactor = coreSplitInfo_.rAlignBlockTailFactor
        // 否则尾核处理的block 还要继续分ub, ,同样计算子ub能容纳的 block数，ubParamInfo_.rTailCoreUbAlignFactor = ubParamInfo_.rMainCoreUbAlignFactor
        ubParamInfo_.rTailCoreUbAlignFactor = (ubParamInfo_.rMainCoreUbAlignFactor >= coreSplitInfo_.rAlignBlockTailFactor) ? coreSplitInfo_.rAlignBlockTailFactor : ubParamInfo_.rMainCoreUbAlignFactor;
        ubParamInfo_.rTailCoreUbFactor = ubParamInfo_.rTailCoreUbAlignFactor * basicInfo_.rTransElem;
        ubParamInfo_.rTailCoreUbCount = Ops::Base::CeilDiv(coreSplitInfo_.rBlockTailFactor, ubParamInfo_.rTailCoreUbFactor);
        ubParamInfo_.rTailCoreTailUbAlignFactor = coreSplitInfo_.rAlignBlockTailFactor - (ubParamInfo_.rTailCoreUbCount - 1) * ubParamInfo_.rTailCoreUbAlignFactor;
        ubParamInfo_.rTailCoreTailUbFactor = ubParamInfo_.rTailCoreTailUbAlignFactor * basicInfo_.rTransElem;
 
        // c 方向ub参数
        ubParamInfo_.cMainCoreUbAlignFactor = basicInfo_.cAlignBlock;;
        ubParamInfo_.cMainCoreUbFactor = basicInfo_.cAlignBlockElem;
        ubParamInfo_.cMainCoreUbCount = 1; 
        ubParamInfo_.cMainCoreTailUbAlignFactor = ubParamInfo_.cMainCoreUbAlignFactor;
        ubParamInfo_.cMainCoreTailUbFactor = ubParamInfo_.cMainCoreUbFactor;
        //尾核
        ubParamInfo_.cTailCoreUbAlignFactor = basicInfo_.cAlignBlock;
        ubParamInfo_.cTailCoreUbFactor = basicInfo_.cAlignBlockElem;
        ubParamInfo_.cTailCoreUbCount = 1;
        ubParamInfo_.cTailCoreTailUbAlignFactor = ubParamInfo_.cTailCoreUbAlignFactor;
        ubParamInfo_.cTailCoreTailUbFactor = ubParamInfo_.cTailCoreUbFactor;

        basicInfo_.mainCoreComputeLoopCount = ubParamInfo_.rMainCoreUbCount;
        basicInfo_.tailCoreComputeLoopCount = ubParamInfo_.rTailCoreUbCount;

        coreSplitInfo_.cAlignBlockFactor = basicInfo_.cAlignBlock;
        coreSplitInfo_.cBlockFactor = basicInfo_.cAlignBlockElem;
        coreSplitInfo_.cBlockCount = 1;
        coreSplitInfo_.cAlignBlockTailFactor = coreSplitInfo_.cAlignBlockFactor;
        coreSplitInfo_.cBlockTailFactor = coreSplitInfo_.cBlockFactor;
        //kernel侧需要的tiling参数 ub 全载 情况下
        // 主核 转置的 r方向的长度rMainCoreUbFactor， rMainCoreTailUbFactor， c方向长度cMainCoreUbFactor， cMainCoreTailUbFactor = 0
        // 尾核 转置的 r方向的长度rTailCoreUbFactor， rTailCoreTailUbFactor， c方向长度cTailCoreUbFactor， cTailCoreTailUbFactor = 0
        // compute 循环次数 主核computeLoopCount = ubParamInfo_.rMainCoreUbCount; 尾核computeLoopCount = ubParamInfo_.rTailCoreUbCount;
        // 转置repeattimes 根据 ub内的r 和c 谁长 按谁转置，根据转置方向具体计算
        // 由于 r, c 不一定是 16 对齐，搬出的时候 要注意偏移
        //
    }
}
 
void TransposeVCONVTiling::CalcRFullLoadCUbSplitInfo()
{
    ubParamInfo_.moveFlag = false;
    if (coreSplitInfo_.cBlockFactor * basicInfo_.rAlignBlockElem * shapeInfo_.eleLenInBytes <= basicInfo_.availableUbSize)
    {
        OP_LOGD(context_->GetNodeName(), "Entering CalcRFullLoadCUbSplitInfo if branch");
        //ub 全载
        //主核ub参数 r 方向
        ubParamInfo_.rMainCoreUbAlignFactor = basicInfo_.rAlignBlock;
        ubParamInfo_.rMainCoreUbFactor = basicInfo_.rAlignBlockElem;
        ubParamInfo_.rMainCoreUbCount = 1;
        ubParamInfo_.rMainCoreTailUbAlignFactor = ubParamInfo_.rMainCoreUbAlignFactor;
        ubParamInfo_.rMainCoreTailUbFactor = ubParamInfo_.rMainCoreUbFactor;
 
        //尾核ub参数
        ubParamInfo_.rTailCoreUbAlignFactor = basicInfo_.rAlignBlock;
        ubParamInfo_.rTailCoreUbFactor = basicInfo_.rAlignBlockElem;
        ubParamInfo_.rTailCoreUbCount = 1;
        ubParamInfo_.rTailCoreTailUbAlignFactor = ubParamInfo_.rTailCoreUbAlignFactor;
        ubParamInfo_.rTailCoreTailUbFactor = ubParamInfo_.rTailCoreUbFactor;
 
        // c 方向ub参数
        ubParamInfo_.cMainCoreUbAlignFactor = coreSplitInfo_.cAlignBlockFactor;
        ubParamInfo_.cMainCoreUbFactor = coreSplitInfo_.cBlockFactor;
        ubParamInfo_.cMainCoreUbCount = 1; 
        ubParamInfo_.cMainCoreTailUbAlignFactor = ubParamInfo_.cMainCoreUbAlignFactor;
        ubParamInfo_.cMainCoreTailUbFactor = ubParamInfo_.cMainCoreUbFactor;
        //尾核
        ubParamInfo_.cTailCoreUbAlignFactor = coreSplitInfo_.cAlignBlockTailFactor;
        ubParamInfo_.cTailCoreUbFactor = coreSplitInfo_.cBlockTailFactor;
        ubParamInfo_.cTailCoreUbCount = 1;
        ubParamInfo_.cTailCoreTailUbAlignFactor = ubParamInfo_.cTailCoreUbAlignFactor;
        ubParamInfo_.cTailCoreTailUbFactor = ubParamInfo_.cTailCoreUbFactor;
        basicInfo_.mainCoreComputeLoopCount = 1;
        basicInfo_.tailCoreComputeLoopCount = 1;
 
        coreSplitInfo_.rAlignBlockFactor = basicInfo_.rAlignBlock;
        coreSplitInfo_.rBlockFactor = basicInfo_.rAlignBlockElem;
        coreSplitInfo_.rBlockCount = 1;
        coreSplitInfo_.rAlignBlockTailFactor = coreSplitInfo_.rAlignBlockFactor;
        coreSplitInfo_.rBlockTailFactor = coreSplitInfo_.rBlockFactor;
 
        //kernel侧需要的tiling参数 ub 全载 情况下
        // 主核 转置的 r方向的长度rMainCoreUbFactor， rMainCoreTailUbFactor = 0， c方向长度cMainCoreUbFactor， cMainCoreTailUbFactor = 0
        // 尾核 转置的 r方向的长度rTailCoreUbFactor， rTailCoreTailUbFactor = 0， c方向长度cTailCoreUbFactor， cTailCoreTailUbFactor = 0
        // compute 循环次数 主核 computeLoopCount = ubParamInfo_.rMainCoreUbCount = 1; 尾核computeLoopCount = ubParamInfo_.rMainCoreUbCount = 1;
        // 转置repeattimes 根据 ub内的r 和c 谁长 按谁转置，根据转置方向具体计算
        // 由于 r, c 不一定是 16 对齐，搬出的时候 要注意偏移
 
    } else {
        OP_LOGD(context_->GetNodeName(), "Entering CalcRFullLoadCUbSplitInfo else branch");
        // c ub 非 全载
        //主核ub参数 r 方向
        ubParamInfo_.rMainCoreUbAlignFactor = basicInfo_.rAlignBlock;
        ubParamInfo_.rMainCoreUbFactor = basicInfo_.rAlignBlockElem;
        ubParamInfo_.rMainCoreUbCount = 1;
        ubParamInfo_.rMainCoreTailUbAlignFactor = ubParamInfo_.rMainCoreUbAlignFactor;
        ubParamInfo_.rMainCoreTailUbFactor = ubParamInfo_.rMainCoreUbFactor;
 
        //尾核ub参数
        ubParamInfo_.rTailCoreUbAlignFactor = basicInfo_.rAlignBlock;
        ubParamInfo_.rTailCoreUbFactor = basicInfo_.rAlignBlockElem;
        ubParamInfo_.rTailCoreUbCount = 1;
        ubParamInfo_.rTailCoreTailUbAlignFactor = ubParamInfo_.rTailCoreUbAlignFactor;
        ubParamInfo_.rTailCoreTailUbFactor = ubParamInfo_.rTailCoreUbFactor;
 
        // c 方向ub参数
        ubParamInfo_.cMainCoreUbAlignFactor = basicInfo_.availableUbSize / shapeInfo_.eleLenInBytes / basicInfo_.rAlignBlockElem / basicInfo_.cTransElem;
        ubParamInfo_.cMainCoreUbFactor = ubParamInfo_.cMainCoreUbAlignFactor * basicInfo_.cTransElem;
        ubParamInfo_.cMainCoreUbCount = Ops::Base::CeilDiv(coreSplitInfo_.cBlockFactor, ubParamInfo_.cMainCoreUbFactor); 
        ubParamInfo_.cMainCoreTailUbAlignFactor = coreSplitInfo_.cAlignBlockFactor - (ubParamInfo_.cMainCoreUbCount - 1) * ubParamInfo_.cMainCoreUbAlignFactor;
        ubParamInfo_.cMainCoreTailUbFactor = ubParamInfo_.cMainCoreTailUbAlignFactor * basicInfo_.cTransElem;
        //尾核
        ubParamInfo_.cTailCoreUbAlignFactor = (ubParamInfo_.cMainCoreUbAlignFactor >= coreSplitInfo_.cAlignBlockTailFactor) ?  coreSplitInfo_.cAlignBlockTailFactor : ubParamInfo_.cMainCoreUbAlignFactor;
        ubParamInfo_.cTailCoreUbFactor = ubParamInfo_.cTailCoreUbAlignFactor * basicInfo_.cTransElem;
        ubParamInfo_.cTailCoreUbCount = Ops::Base::CeilDiv(coreSplitInfo_.cBlockTailFactor, ubParamInfo_.cTailCoreUbFactor);
        ubParamInfo_.cTailCoreTailUbAlignFactor = coreSplitInfo_.cAlignBlockTailFactor - (ubParamInfo_.cTailCoreUbCount - 1) * ubParamInfo_.cTailCoreUbAlignFactor;
        ubParamInfo_.cTailCoreTailUbFactor = ubParamInfo_.cTailCoreTailUbAlignFactor * basicInfo_.cTransElem;
        
        basicInfo_.mainCoreComputeLoopCount = ubParamInfo_.cMainCoreUbCount;
        basicInfo_.tailCoreComputeLoopCount = ubParamInfo_.cTailCoreUbCount;
 
        coreSplitInfo_.rAlignBlockFactor = basicInfo_.rAlignBlock;
        coreSplitInfo_.rBlockFactor = basicInfo_.rAlignBlockElem;
        coreSplitInfo_.rBlockCount = 1;
        coreSplitInfo_.rAlignBlockTailFactor = coreSplitInfo_.rAlignBlockFactor;
        coreSplitInfo_.rBlockTailFactor = coreSplitInfo_.rBlockFactor;
        //kernel侧需要的tiling参数 ub 全载 情况下
        // 主核 转置的 r方向的长度rMainCoreUbFactor， rMainCoreTailUbFactor = 0， c方向长度cMainCoreUbFactor， cMainCoreTailUbFactor
        // 尾核 转置的 r方向的长度rTailCoreUbFactor， rTailCoreTailUbFactor = 0， c方向长度cTailCoreUbFactor， cTailCoreTailUbFactor
        // compute 循环次数 主核 computeLoopCount = ubParamInfo_.cMainCoreUbCount; 尾核computeLoopCount = ubParamInfo_.cTailCoreUbCount;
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
    ubParamInfo_.moveFlag = false;
    ubParamInfo_.rMainCoreUbAlignFactor = coreSplitInfo_.rAlignBlockFactor;
    ubParamInfo_.rMainCoreUbFactor = coreSplitInfo_.rBlockFactor;
    ubParamInfo_.rMainCoreUbCount = 1;
    ubParamInfo_.rMainCoreTailUbAlignFactor = ubParamInfo_.rMainCoreUbAlignFactor;
    ubParamInfo_.rMainCoreTailUbFactor = ubParamInfo_.rMainCoreUbFactor;
 
    //尾核ub参数
    ubParamInfo_.rTailCoreUbAlignFactor = coreSplitInfo_.rAlignBlockTailFactor;
    ubParamInfo_.rTailCoreUbFactor = coreSplitInfo_.rBlockTailFactor;
    ubParamInfo_.rTailCoreUbCount = 1;
    ubParamInfo_.rTailCoreTailUbAlignFactor = ubParamInfo_.rTailCoreUbAlignFactor;
    ubParamInfo_.rTailCoreTailUbFactor = ubParamInfo_.rTailCoreUbFactor;
 
    // c 方向ub参数
    ubParamInfo_.cMainCoreUbAlignFactor = basicInfo_.availableUbSize / shapeInfo_.eleLenInBytes / coreSplitInfo_.rBlockFactor / basicInfo_.rTransElem;
    ubParamInfo_.cMainCoreUbFactor = ubParamInfo_.cMainCoreUbAlignFactor * basicInfo_.cTransElem;
    ubParamInfo_.cMainCoreUbCount = Ops::Base::CeilDiv(basicInfo_.cAlignBlockElem, ubParamInfo_.cMainCoreUbFactor);
    ubParamInfo_.cMainCoreTailUbAlignFactor = basicInfo_.cAlignBlock - (ubParamInfo_.cMainCoreUbCount - 1) * ubParamInfo_.cMainCoreUbAlignFactor;
    ubParamInfo_.cMainCoreTailUbFactor = ubParamInfo_.cMainCoreTailUbAlignFactor * basicInfo_.cTransElem;
    //尾核
    // ubParamInfo_.cTailCoreUbAlignFactor = basicInfo_.availableUbSize / shapeInfo_.eleLenInBytes / coreSplitInfo_.rBlockTailFactor / basicInfo_.rTransElem;
    // ubParamInfo_.cTailCoreUbFactor = ubParamInfo_.cTailCoreUbAlignFactor * basicInfo_.cTransElem;
    // ubParamInfo_.cTailCoreUbCount = Ops::Base::CeilDiv(basicInfo_.cAlignBlockElem, ubParamInfo_.cTailCoreUbFactor);;
    // ubParamInfo_.cTailCoreTailUbAlignFactor = basicInfo_.cAlignBlock - (ubParamInfo_.cTailCoreUbCount - 1) * ubParamInfo_.cTailCoreUbAlignFactor;
    // ubParamInfo_.cTailCoreTailUbFactor = ubParamInfo_.cTailCoreTailUbAlignFactor * basicInfo_.cTransElem;

    ubParamInfo_.cTailCoreUbAlignFactor = ubParamInfo_.cMainCoreUbAlignFactor;
    ubParamInfo_.cTailCoreUbFactor = ubParamInfo_.cMainCoreUbFactor;
    ubParamInfo_.cTailCoreUbCount = ubParamInfo_.cMainCoreUbCount;
    ubParamInfo_.cTailCoreTailUbAlignFactor = ubParamInfo_.cMainCoreTailUbAlignFactor;
    ubParamInfo_.cTailCoreTailUbFactor = ubParamInfo_.cMainCoreTailUbFactor;

    basicInfo_.mainCoreComputeLoopCount = ubParamInfo_.cMainCoreUbCount;
    basicInfo_.tailCoreComputeLoopCount = ubParamInfo_.cTailCoreUbCount;
 
    coreSplitInfo_.cAlignBlockFactor = basicInfo_.cAlignBlock;
    coreSplitInfo_.cBlockFactor = basicInfo_.cAlignBlockElem;
    coreSplitInfo_.cBlockCount = 1;
    coreSplitInfo_.cAlignBlockTailFactor = coreSplitInfo_.cAlignBlockFactor;
    coreSplitInfo_.cBlockTailFactor = coreSplitInfo_.cBlockFactor;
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
    tilingKey_ = static_cast<int64_t>(SplitMode::VCONV_TRANSPOSE_10007);
}

void TransposeVCONVTiling::CalcTilingStrategyForNRC() {
    //n分核和r分核的，offset 不一样
    //r 分核 //第一层循环次数是n的大小，nIdx, 比如第0核：第一次ub是n=0,rblockFacor，第二次ub是n=1,rblockFacor，第三次ub是n=2的rblockFator
    //所以第一次ub的offset = nIdx * rLen * cLen,
    //coreoffset = blockIdx_ * rMainCoreUbFactor * cLen;
    if (basicInfo_.rTransElem * basicInfo_.cAlignBlockElem * shapeInfo_.eleLenInBytes <= basicInfo_.availableUbSize) {
        //
        ubParamInfo_.moveFlag = true;
        if (basicInfo_.rAlignBlockElem * basicInfo_.cAlignBlockElem * shapeInfo_.eleLenInBytes <= basicInfo_.availableUbSize) {
            OP_LOGD(context_->GetNodeName(), "Entering CalcTilingStrategyForNRC ub full load branch");
            // r c ub全载，n 就是核数
            //core split info
            coreSplitInfo_.rAlignBlockFactor = basicInfo_.rAlignBlock;
            coreSplitInfo_.rBlockFactor = basicInfo_.rAlignBlockElem;
            coreSplitInfo_.rBlockCount = 1;
            coreSplitInfo_.rAlignBlockTailFactor = basicInfo_.rAlignBlock;
            coreSplitInfo_.rBlockTailFactor = basicInfo_.rAlignBlockElem;

            coreSplitInfo_.cAlignBlockFactor = basicInfo_.cAlignBlock;
            coreSplitInfo_.cBlockFactor = basicInfo_.cAlignBlockElem;
            coreSplitInfo_.cBlockCount = 1;
            coreSplitInfo_.cAlignBlockTailFactor = basicInfo_.cAlignBlock;
            coreSplitInfo_.cBlockTailFactor = basicInfo_.cAlignBlockElem;

            //ubsplit info
            ubParamInfo_.rMainCoreUbAlignFactor = basicInfo_.rAlignBlock;
            // ubParamInfo_.rMainCoreUbFactor = basicInfo_.rAlignBlockElem;

            //r, c都能全载，ub处理r的长度
            ubParamInfo_.rMainCoreUbFactor = basicInfo_.rLen;
            ubParamInfo_.rMainCoreUbCount = 1; 
            ubParamInfo_.rMainCoreTailUbAlignFactor = ubParamInfo_.rMainCoreUbAlignFactor;
            ubParamInfo_.rMainCoreTailUbFactor = ubParamInfo_.rMainCoreUbFactor;
            //尾核
            ubParamInfo_.rTailCoreUbAlignFactor = basicInfo_.rAlignBlock;
            ubParamInfo_.rTailCoreUbFactor = basicInfo_.rLen;
            // ubParamInfo_.rTailCoreUbFactor = basicInfo_.rAlignBlockElem;
            ubParamInfo_.rTailCoreUbCount = 1;
            ubParamInfo_.rTailCoreTailUbAlignFactor = ubParamInfo_.rTailCoreUbAlignFactor;
            ubParamInfo_.rTailCoreTailUbFactor = ubParamInfo_.rTailCoreUbFactor;
    
            // c 方向ub参数
            ubParamInfo_.cMainCoreUbAlignFactor = basicInfo_.cAlignBlock;
            ubParamInfo_.cMainCoreUbFactor = basicInfo_.cAlignBlockElem;
            ubParamInfo_.cMainCoreUbCount = 1; 
            ubParamInfo_.cMainCoreTailUbAlignFactor = ubParamInfo_.cMainCoreUbAlignFactor;
            ubParamInfo_.cMainCoreTailUbFactor = ubParamInfo_.cMainCoreUbFactor;
            //尾核
            ubParamInfo_.cTailCoreUbAlignFactor = basicInfo_.cAlignBlock;
            ubParamInfo_.cTailCoreUbFactor = basicInfo_.cAlignBlockElem;
            ubParamInfo_.cTailCoreUbCount = 1;
            ubParamInfo_.cTailCoreTailUbAlignFactor = ubParamInfo_.cTailCoreUbAlignFactor;
            ubParamInfo_.cTailCoreTailUbFactor = ubParamInfo_.cTailCoreUbFactor;

            basicInfo_.mainCoreComputeLoopCount = 1;
            basicInfo_.tailCoreComputeLoopCount = 1;
            basicInfo_.usedCoreNum = (basicInfo_.nLen >= platInfo_.coreNum) ? platInfo_.coreNum : basicInfo_.nLen;
            // r,c  ub全载，如果core=4,n=3, n方向循环次数3 / 4=1，n=5,n方向循环次数 5 /4 = 2，
            // 要区分whoblockdim 和tailBlockdim
            coreSplitInfo_.wholeBlockDim = (basicInfo_.nLen % basicInfo_.usedCoreNum == 0) ? basicInfo_.usedCoreNum : basicInfo_.nLen % basicInfo_.usedCoreNum;
            coreSplitInfo_.tailBlockDim = basicInfo_.usedCoreNum - coreSplitInfo_.wholeBlockDim;
            //主核 n 方向循环次数
            coreSplitInfo_.nBlockFactor  = Ops::Base::CeilDiv(basicInfo_.nLen, basicInfo_.usedCoreNum);
            //尾核 n 方向循环次数
            coreSplitInfo_.nBlockTailFactor = basicInfo_.nLen % coreSplitInfo_.nBlockFactor ;
            basicInfo_.isNSplit = true;
        } else {
            // r 不能ub全载，
            OP_LOGD(context_->GetNodeName(), "Entering CalcTilingStrategyForNRC r not ub full load branch");
            if (basicInfo_.nLen >= platInfo_.coreNum) {
                OP_LOGD(context_->GetNodeName(), "Entering CalcTilingStrategyForNRC nLen greater than coreNUm");
                //n 分核
                basicInfo_.usedCoreNum = platInfo_.coreNum;
                // r分ub，c全载
                coreSplitInfo_.nBlockFactor = Ops::Base::CeilDiv(basicInfo_.nLen, basicInfo_.usedCoreNum);
                coreSplitInfo_.nBlockTailFactor = basicInfo_.nLen - (basicInfo_.usedCoreNum - 1) * coreSplitInfo_.nBlockFactor;

                coreSplitInfo_.rAlignBlockFactor = basicInfo_.rAlignBlock;
                coreSplitInfo_.rBlockFactor = basicInfo_.rAlignBlockElem;
                coreSplitInfo_.rBlockCount = 1;
                coreSplitInfo_.rAlignBlockTailFactor = basicInfo_.rAlignBlock;
                coreSplitInfo_.rBlockTailFactor = basicInfo_.rAlignBlockElem;
                basicInfo_.isRSplit = true;
                basicInfo_.isNSplit = true;

                coreSplitInfo_.cAlignBlockFactor = basicInfo_.cAlignBlock;
                coreSplitInfo_.cBlockFactor = basicInfo_.cAlignBlockElem;
                coreSplitInfo_.cBlockCount = 1;
                coreSplitInfo_.cAlignBlockTailFactor = basicInfo_.cAlignBlock;
                coreSplitInfo_.cBlockTailFactor = basicInfo_.cAlignBlockElem;

                //r分ub参数
                //ubsplit info
                ubParamInfo_.rMainCoreUbAlignFactor = basicInfo_.availableUbSize / shapeInfo_.eleLenInBytes / basicInfo_.cAlignBlockElem / basicInfo_.rTransElem;
                ubParamInfo_.rMainCoreUbFactor = ubParamInfo_.rMainCoreUbAlignFactor * basicInfo_.rTransElem;
                ubParamInfo_.rMainCoreUbCount = Ops::Base::CeilDiv(basicInfo_.rAlignBlockElem, ubParamInfo_.rMainCoreUbFactor); 
                ubParamInfo_.rMainCoreTailUbAlignFactor = basicInfo_.rAlignBlock - (ubParamInfo_.rMainCoreUbCount - 1) * ubParamInfo_.rMainCoreUbAlignFactor;
                ubParamInfo_.rMainCoreTailUbFactor = ubParamInfo_.rMainCoreTailUbAlignFactor * basicInfo_.rTransElem;
                //尾核
                ubParamInfo_.rTailCoreUbAlignFactor = ubParamInfo_.rMainCoreUbAlignFactor;
                ubParamInfo_.rTailCoreUbFactor = ubParamInfo_.rMainCoreUbFactor;
                ubParamInfo_.rTailCoreUbCount = ubParamInfo_.rMainCoreUbCount;
                ubParamInfo_.rTailCoreTailUbAlignFactor = ubParamInfo_.rMainCoreTailUbAlignFactor;
                ubParamInfo_.rTailCoreTailUbFactor = ubParamInfo_.rMainCoreTailUbFactor;

                // c 方向ub参数
                ubParamInfo_.cMainCoreUbAlignFactor = basicInfo_.cAlignBlock;;
                ubParamInfo_.cMainCoreUbFactor = basicInfo_.cAlignBlockElem;
                ubParamInfo_.cMainCoreUbCount = 1; 
                ubParamInfo_.cMainCoreTailUbAlignFactor = ubParamInfo_.cMainCoreUbAlignFactor;
                ubParamInfo_.cMainCoreTailUbFactor = ubParamInfo_.cMainCoreUbFactor;
                //尾核
                ubParamInfo_.cTailCoreUbAlignFactor = basicInfo_.cAlignBlock;
                ubParamInfo_.cTailCoreUbFactor = basicInfo_.cAlignBlockElem;
                ubParamInfo_.cTailCoreUbCount = 1;
                ubParamInfo_.cTailCoreTailUbAlignFactor = ubParamInfo_.cTailCoreUbAlignFactor;
                ubParamInfo_.cTailCoreTailUbFactor = ubParamInfo_.cTailCoreUbFactor;

                //ub循环次数
                basicInfo_.mainCoreComputeLoopCount = ubParamInfo_.rMainCoreUbCount;
                basicInfo_.tailCoreComputeLoopCount = ubParamInfo_.rMainCoreUbCount;
            } else {
                OP_LOGD(context_->GetNodeName(), "Entering CalcTilingStrategyForNRC nLen less than coreNUm");
                if (basicInfo_.rAlignBlock >= platInfo_.coreNum) {
                    OP_LOGD(context_->GetNodeName(), "Entering CalcTilingStrategyForNRC rAlignBlock greater than coreNUm");
                    //n < coreNum, n 分ub，r分核
                    // CalcRSplitInfo();
                    coreSplitInfo_.nBlockFactor  = basicInfo_.nLen;
                    coreSplitInfo_.nBlockTailFactor = 0;
                    basicInfo_.usedCoreNum = platInfo_.coreNum;
                    basicInfo_.isRSplit = true;

                    coreSplitInfo_.rAlignBlockFactor = Ops::Base::CeilDiv(basicInfo_.rAlignBlock, platInfo_.coreNum);
                    coreSplitInfo_.rBlockFactor = coreSplitInfo_.rAlignBlockFactor * basicInfo_.rTransElem;
                    coreSplitInfo_.rBlockCount = basicInfo_.usedCoreNum;
                    coreSplitInfo_.rAlignBlockTailFactor = coreSplitInfo_.rAlignBlockFactor - 1;
                    coreSplitInfo_.rBlockTailFactor = coreSplitInfo_.rAlignBlockTailFactor * basicInfo_.rTransElem;
                    //r 分核
                    if (coreSplitInfo_.rBlockFactor * basicInfo_.cAlignBlockElem * shapeInfo_.eleLenInBytes <= basicInfo_.availableUbSize) {
                        OP_LOGD(context_->GetNodeName(), "Entering CalcTilingStrategyForNRC rBlockFactor fullload");
                        //r分ub参数
                        // rBlockFactor 能全载
                        //ubsplit info
                        ubParamInfo_.rMainCoreUbAlignFactor = coreSplitInfo_.rAlignBlockFactor;
                        ubParamInfo_.rMainCoreUbFactor = coreSplitInfo_.rBlockFactor;
                        ubParamInfo_.rMainCoreUbCount = 1; 
                        ubParamInfo_.rMainCoreTailUbAlignFactor = ubParamInfo_.rMainCoreUbAlignFactor;
                        ubParamInfo_.rMainCoreTailUbFactor = ubParamInfo_.rMainCoreUbFactor;
                        //尾核
                        ubParamInfo_.rTailCoreUbAlignFactor = coreSplitInfo_.rAlignBlockTailFactor;
                        ubParamInfo_.rTailCoreUbFactor = coreSplitInfo_.rBlockTailFactor;
                        ubParamInfo_.rTailCoreUbCount = 1;
                        ubParamInfo_.rTailCoreTailUbAlignFactor = ubParamInfo_.rTailCoreUbAlignFactor;
                        ubParamInfo_.rTailCoreTailUbFactor = ubParamInfo_.rTailCoreUbFactor;

                        // c 方向ub参数
                        ubParamInfo_.cMainCoreUbAlignFactor = basicInfo_.cAlignBlock;
                        ubParamInfo_.cMainCoreUbFactor = basicInfo_.cAlignBlockElem;
                        ubParamInfo_.cMainCoreUbCount = 1; 
                        ubParamInfo_.cMainCoreTailUbAlignFactor = ubParamInfo_.cMainCoreUbAlignFactor;
                        ubParamInfo_.cMainCoreTailUbFactor = ubParamInfo_.cMainCoreUbFactor;
                        //尾核
                        ubParamInfo_.cTailCoreUbAlignFactor = basicInfo_.cAlignBlock;
                        ubParamInfo_.cTailCoreUbFactor = basicInfo_.cAlignBlockElem;
                        ubParamInfo_.cTailCoreUbCount = 1;
                        ubParamInfo_.cTailCoreTailUbAlignFactor = ubParamInfo_.cTailCoreUbAlignFactor;
                        ubParamInfo_.cTailCoreTailUbFactor = ubParamInfo_.cTailCoreUbFactor;

                        coreSplitInfo_.wholeBlockDim = (basicInfo_.rAlignBlock % basicInfo_.usedCoreNum == 0) ? basicInfo_.usedCoreNum : basicInfo_.nLen % basicInfo_.usedCoreNum;
                        coreSplitInfo_.tailBlockDim = basicInfo_.usedCoreNum - coreSplitInfo_.wholeBlockDim;
                        // //主核 n 方向循环次数
                        // coreSplitInfo_.nBlockFactor  = Ops::Base::CeilDiv(basicInfo_.nLen, basicInfo_.usedCoreNum);
                        // //尾核 n 方向循环次数
                        // coreSplitInfo_.nBlockTailFactor = basicInfo_.nLen % coreSplitInfo_.nBlockFactor ;
                        //ub循环次数
                        basicInfo_.mainCoreComputeLoopCount = 1;
                        basicInfo_.tailCoreComputeLoopCount = 1;
                    } else {
                        OP_LOGD(context_->GetNodeName(), "Entering CalcTilingStrategyForNRC rBlockFactor  not fullload");
                        //rBlockFactor 不能ub全载，
                        //r分ub参数
                        //ubsplit info
                        ubParamInfo_.rMainCoreUbAlignFactor = basicInfo_.availableUbSize / shapeInfo_.eleLenInBytes / basicInfo_.cAlignBlockElem / basicInfo_.rTransElem;
                        ubParamInfo_.rMainCoreUbFactor = ubParamInfo_.rMainCoreUbAlignFactor * basicInfo_.rTransElem;
                        ubParamInfo_.rMainCoreUbCount = Ops::Base::CeilDiv(coreSplitInfo_.rBlockFactor, ubParamInfo_.rMainCoreUbFactor); 
                        ubParamInfo_.rMainCoreTailUbAlignFactor = coreSplitInfo_.rAlignBlockFactor - (ubParamInfo_.rMainCoreUbCount - 1) * ubParamInfo_.rMainCoreUbAlignFactor;
                        ubParamInfo_.rMainCoreTailUbFactor = ubParamInfo_.rMainCoreTailUbAlignFactor * basicInfo_.rTransElem;
                        //尾核
                        ubParamInfo_.rTailCoreUbAlignFactor = (ubParamInfo_.rMainCoreUbAlignFactor >= coreSplitInfo_.rAlignBlockTailFactor) ? coreSplitInfo_.rAlignBlockTailFactor : ubParamInfo_.rMainCoreUbAlignFactor;
                        ubParamInfo_.rTailCoreUbFactor = ubParamInfo_.rTailCoreUbAlignFactor * basicInfo_.rTransElem;
                        ubParamInfo_.rTailCoreUbCount = Ops::Base::CeilDiv(coreSplitInfo_.rBlockTailFactor, ubParamInfo_.rTailCoreUbFactor);
                        ubParamInfo_.rTailCoreTailUbAlignFactor = coreSplitInfo_.rAlignBlockTailFactor - (ubParamInfo_.rTailCoreUbCount - 1) * ubParamInfo_.rTailCoreUbAlignFactor;
                        ubParamInfo_.rTailCoreTailUbFactor = ubParamInfo_.rTailCoreTailUbAlignFactor * basicInfo_.rTransElem;

                        // c 方向ub参数
                        ubParamInfo_.cMainCoreUbAlignFactor = basicInfo_.cAlignBlock;;
                        ubParamInfo_.cMainCoreUbFactor = basicInfo_.cAlignBlockElem;
                        ubParamInfo_.cMainCoreUbCount = 1; 
                        ubParamInfo_.cMainCoreTailUbAlignFactor = ubParamInfo_.cMainCoreUbAlignFactor;
                        ubParamInfo_.cMainCoreTailUbFactor = ubParamInfo_.cMainCoreUbFactor;
                        //尾核
                        ubParamInfo_.cTailCoreUbAlignFactor = basicInfo_.cAlignBlock;
                        ubParamInfo_.cTailCoreUbFactor = basicInfo_.cAlignBlockElem;
                        ubParamInfo_.cTailCoreUbCount = 1;
                        ubParamInfo_.cTailCoreTailUbAlignFactor = ubParamInfo_.cTailCoreUbAlignFactor;
                        ubParamInfo_.cTailCoreTailUbFactor = ubParamInfo_.cTailCoreUbFactor;

                        coreSplitInfo_.wholeBlockDim = (basicInfo_.rAlignBlock % basicInfo_.usedCoreNum == 0) ? basicInfo_.usedCoreNum : basicInfo_.nLen % basicInfo_.usedCoreNum;
                        coreSplitInfo_.tailBlockDim = basicInfo_.usedCoreNum - coreSplitInfo_.wholeBlockDim;

                        basicInfo_.mainCoreComputeLoopCount = ubParamInfo_.rMainCoreUbCount;
                        basicInfo_.tailCoreComputeLoopCount = ubParamInfo_.rTailCoreUbCount;
                    }
                } else {
                    // rBlockCount < coreNum and n < coreNum
                    //n， r 一起分核
                    basicInfo_.isNRSplit = true;
                    OP_LOGD(context_->GetNodeName(), "Entering CalcTilingStrategyForNRC nr split core");
                    // CalcRSplitInfo();
                    int64_t nrTotal = Ops::Base::CeilDiv(tiling_->nLen * tiling_->rLen, tiling_->rTransElem);
                    // basicInfo_.usedCoreNum = nrTotal < platInfo_.coreNum ? nrTotal : platInfo_.coreNum;
                    coreSplitInfo_.nBlockFactor  = 1;
                    coreSplitInfo_.nBlockTailFactor = 1;
                    //nr分核参数
                    coreSplitInfo_.nrAlignBlockFactor = Ops::Base::CeilDiv(nrTotal, basicInfo_.usedCoreNum);
                    coreSplitInfo_.nrBlockFactor = coreSplitInfo_.nrAlignBlockFactor * tiling_->rTransElem;
                    coreSplitInfo_.nrBlockCount = Ops::Base::CeilDiv(nrTotal, coreSplitInfo_.nrAlignBlockFactor);
                    coreSplitInfo_.nrAlignBlockTailFactor = nrTotal % coreSplitInfo_.nrAlignBlockFactor;
                    coreSplitInfo_.nrBlockTailFactor = coreSplitInfo_.nrAlignBlockTailFactor * tiling_->rTransElem;
                    basicInfo_.usedCoreNum = coreSplitInfo_.nrBlockCount;
                    coreSplitInfo_.wholeBlockDim = basicInfo_.usedCoreNum -1;
                    coreSplitInfo_.tailBlockDim = basicInfo_.usedCoreNum - coreSplitInfo_.wholeBlockDim;
                    // ub参数
                    // 主核ub参数
                    int64_t ubMaxR = basicInfo_.availableUbSize / shapeInfo_.eleLenInBytes / basicInfo_.cAlignBlockElem / basicInfo_.rTransElem;
                    ubParamInfo_.rMainCoreUbAlignFactor = (ubMaxR >= coreSplitInfo_.nrAlignBlockFactor ) ? coreSplitInfo_.nrAlignBlockFactor  : ubMaxR;
                    
                    ubParamInfo_.rMainCoreUbFactor = ubParamInfo_.rMainCoreUbAlignFactor * basicInfo_.rTransElem;
                    ubParamInfo_.rMainCoreUbCount = Ops::Base::CeilDiv(coreSplitInfo_.nrAlignBlockFactor , ubParamInfo_.rMainCoreUbAlignFactor);
                    ubParamInfo_.rMainCoreTailUbAlignFactor = coreSplitInfo_.nrAlignBlockFactor  - (ubParamInfo_.rMainCoreUbCount - 1) * ubParamInfo_.rMainCoreUbAlignFactor;
                    ubParamInfo_.rMainCoreTailUbFactor = ubParamInfo_.rMainCoreTailUbAlignFactor * basicInfo_.rTransElem;
                    
                    ubParamInfo_.rTailCoreUbAlignFactor = (ubParamInfo_.rMainCoreUbAlignFactor >= coreSplitInfo_.nrAlignBlockTailFactor) ? coreSplitInfo_.nrAlignBlockTailFactor : ubParamInfo_.rMainCoreUbAlignFactor;
                    ubParamInfo_.rTailCoreUbFactor = ubParamInfo_.rTailCoreUbAlignFactor * basicInfo_.rTransElem;
                    ubParamInfo_.rTailCoreUbCount = Ops::Base::CeilDiv(coreSplitInfo_.nrAlignBlockTailFactor, ubParamInfo_.rTailCoreUbAlignFactor);
                    ubParamInfo_.rTailCoreTailUbAlignFactor = ubParamInfo_.rTailCoreUbAlignFactor - (ubParamInfo_.rTailCoreUbCount - 1) * ubParamInfo_.rTailCoreUbAlignFactor;
                    ubParamInfo_.rTailCoreTailUbFactor = ubParamInfo_.rTailCoreTailUbAlignFactor * basicInfo_.rTransElem;

                    //c方向ub参数
                    ubParamInfo_.cMainCoreUbAlignFactor = basicInfo_.cAlignBlock;;
                    ubParamInfo_.cMainCoreUbFactor = basicInfo_.cAlignBlockElem;
                    ubParamInfo_.cMainCoreUbCount = 1; 
                    ubParamInfo_.cMainCoreTailUbAlignFactor = ubParamInfo_.cMainCoreUbAlignFactor;
                    ubParamInfo_.cMainCoreTailUbFactor = ubParamInfo_.cMainCoreUbFactor;
                    //尾核
                    ubParamInfo_.cTailCoreUbAlignFactor = basicInfo_.cAlignBlock;
                    ubParamInfo_.cTailCoreUbFactor = basicInfo_.cAlignBlockElem;
                    ubParamInfo_.cTailCoreUbCount = 1;
                    ubParamInfo_.cTailCoreTailUbAlignFactor = ubParamInfo_.cTailCoreUbAlignFactor;
                    ubParamInfo_.cTailCoreTailUbFactor = ubParamInfo_.cTailCoreUbFactor;

                    //ub循环次数
                    basicInfo_.mainCoreComputeLoopCount = ubParamInfo_.rMainCoreUbCount;
                    basicInfo_.tailCoreComputeLoopCount = ubParamInfo_.rTailCoreUbCount;
                }
            }
        }
    } else {
        // c不能全载， r 长和不长
        //n， r 一起分核
        CalcRSplitInfo();
        if (basicInfo_.nLen * basicInfo_.rAlignBlock >= platInfo_.coreNum) {
            //c分ub
            int64_t nrAlignBlockFactor = basicInfo_.nLen * coreSplitInfo_.rBlockCount;
            basicInfo_.usedCoreNum = platInfo_.coreNum;
            coreSplitInfo_.nBlockFactor  = Ops::Base::CeilDiv(nrAlignBlockFactor, basicInfo_.usedCoreNum);
            coreSplitInfo_.nBlockTailFactor = nrAlignBlockFactor % coreSplitInfo_.nBlockFactor ;
            coreSplitInfo_.wholeBlockDim = (nrAlignBlockFactor % basicInfo_.usedCoreNum == 0) ? basicInfo_.usedCoreNum : nrAlignBlockFactor % basicInfo_.usedCoreNum;
            coreSplitInfo_.tailBlockDim = basicInfo_.usedCoreNum - coreSplitInfo_.wholeBlockDim;

            //主核r ub参数, r只能载入16
            ubParamInfo_.rMainCoreUbAlignFactor = 1;     
            ubParamInfo_.rMainCoreUbFactor = ubParamInfo_.rMainCoreUbAlignFactor * basicInfo_.rTransElem;
            ubParamInfo_.rMainCoreUbCount = 1;
            ubParamInfo_.rMainCoreTailUbAlignFactor = 1;
            ubParamInfo_.rMainCoreTailUbFactor = ubParamInfo_.rMainCoreTailUbAlignFactor * basicInfo_.rTransElem;
            
            ubParamInfo_.rTailCoreUbAlignFactor = 1;
            ubParamInfo_.rTailCoreUbFactor = ubParamInfo_.rTailCoreUbAlignFactor * basicInfo_.rTransElem;
            ubParamInfo_.rTailCoreUbCount = 1;
            ubParamInfo_.rTailCoreTailUbAlignFactor = 1;
            ubParamInfo_.rTailCoreTailUbFactor = ubParamInfo_.rTailCoreTailUbAlignFactor * basicInfo_.rTransElem;

            //c方向ub参数
            ubParamInfo_.cMainCoreUbAlignFactor = basicInfo_.availableUbSize / shapeInfo_.eleLenInBytes / basicInfo_.rTransElem / basicInfo_.cTransElem;
            ubParamInfo_.cMainCoreUbFactor = ubParamInfo_.cMainCoreUbAlignFactor * basicInfo_.cTransElem;
            ubParamInfo_.cMainCoreUbCount = Ops::Base::CeilDiv(basicInfo_.cAlignBlockElem, ubParamInfo_.cMainCoreUbFactor); 
            ubParamInfo_.cMainCoreTailUbAlignFactor = basicInfo_.cAlignBlock - (ubParamInfo_.cMainCoreUbCount - 1) * ubParamInfo_.cMainCoreUbAlignFactor;
            ubParamInfo_.cMainCoreTailUbFactor = ubParamInfo_.cMainCoreUbFactor * basicInfo_.cTransElem;
            //尾核
            ubParamInfo_.cTailCoreUbAlignFactor = ubParamInfo_.cMainCoreUbAlignFactor;
            ubParamInfo_.cTailCoreUbFactor = ubParamInfo_.cMainCoreUbFactor;
            ubParamInfo_.cTailCoreUbCount = ubParamInfo_.cMainCoreUbCount;
            ubParamInfo_.cTailCoreTailUbAlignFactor = ubParamInfo_.cMainCoreTailUbAlignFactor;
            ubParamInfo_.cTailCoreTailUbFactor = ubParamInfo_.cTailCoreUbFactor;
        } else {
            // n * r * maxC 分核
            // c能借的个数
            CalcRSplitInfo();
            int64_t ubMaxC = basicInfo_.availableUbSize / 2 / basicInfo_.rTransElem / basicInfo_.cTransElem;
            int64_t cNum = Ops::Base::CeilDiv(basicInfo_.cAlignBlock, ubMaxC);
            int64_t nrcAlignBlockFactor = basicInfo_.nLen * coreSplitInfo_.rBlockCount * cNum;
            basicInfo_.usedCoreNum = nrcAlignBlockFactor < platInfo_.coreNum ? nrcAlignBlockFactor : platInfo_.coreNum;
            coreSplitInfo_.wholeBlockDim = (nrcAlignBlockFactor % basicInfo_.usedCoreNum == 0) ? basicInfo_.usedCoreNum : nrcAlignBlockFactor % basicInfo_.usedCoreNum;
            coreSplitInfo_.tailBlockDim = basicInfo_.usedCoreNum - coreSplitInfo_.wholeBlockDim;
            coreSplitInfo_.nBlockFactor  = 1;
            coreSplitInfo_.nBlockTailFactor = 1;
            
            //ub 参数
            //r 方向就是16
            ubParamInfo_.rMainCoreUbAlignFactor = 1;
            ubParamInfo_.rMainCoreUbFactor = 16;
            ubParamInfo_.rMainCoreUbCount = 1;
            ubParamInfo_.rMainCoreTailUbAlignFactor = 16;
            ubParamInfo_.rMainCoreTailUbFactor = 1;
            
            ubParamInfo_.rTailCoreUbAlignFactor = 1;
            ubParamInfo_.rTailCoreUbFactor = 16;
            ubParamInfo_.rTailCoreUbCount = 1;
            ubParamInfo_.rTailCoreTailUbAlignFactor = 16;
            ubParamInfo_.rTailCoreTailUbFactor = 1;

            //c方向ub参数
            ubParamInfo_.cMainCoreUbAlignFactor = ubMaxC;
            ubParamInfo_.cMainCoreUbFactor = ubParamInfo_.cMainCoreUbAlignFactor * basicInfo_.cTransElem;
            ubParamInfo_.cMainCoreUbCount = cNum; 
            ubParamInfo_.cMainCoreTailUbAlignFactor = basicInfo_.cAlignBlock - (ubParamInfo_.cMainCoreUbCount - 1) * ubParamInfo_.cMainCoreUbAlignFactor;
            ubParamInfo_.cMainCoreTailUbFactor = ubParamInfo_.cMainCoreTailUbAlignFactor * basicInfo_.cTransElem;
            //尾核[4,4,4,3,3],主核是3个，尾核个数是2，c分ub的个数是cNum
            //主核肯定是 3块ub，处理的c的长度就是cMainCoreUbFactor；
            //尾核不一样，假设5个核，前三个主核，每个核处理3块ub，尾核，第一个核，处理2个ub，第二个核处理一个ub
            ubParamInfo_.cTailCoreUbAlignFactor = ubMaxC;
            ubParamInfo_.cTailCoreUbFactor = ubParamInfo_.cMainCoreUbFactor;
            ubParamInfo_.cTailCoreUbCount = cNum;
            ubParamInfo_.cTailCoreTailUbAlignFactor = ubParamInfo_.cMainCoreTailUbAlignFactor;
            ubParamInfo_.cTailCoreTailUbFactor = ubParamInfo_.cMainCoreTailUbFactor;
        }
    }
    tilingKey_ = static_cast<int64_t>(SplitMode::VCONV_TRANSPOSE_10008);
}

ge::graphStatus TransposeVCONVTiling::DoTiling()
{
    //calc basic info
    if (shapeInfo_.reducedPerm[0] == 1 and shapeInfo_.reducedPerm[1] == 0) {
        // perm = [1, 0]
        CalcBasiceInfo();
        CalcBlockAndUbSplitInfo();

        WriteTilingData();
        PrintTilingData();
        return SetTilingKeyAndCore();
    } else {
        //perm = [0, 2, 1]
        CalcBasiceInfo();
        CalcTilingStrategyForNRC();

        WriteTilingData();
        PrintTilingData();
        return SetTilingKeyAndCore();
    }
    
}
 
} //namespace TransposeWithVCONV
} //namespace optiling