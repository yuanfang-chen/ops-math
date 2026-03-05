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
 * \file transpose_tiling_with_nchwconv_arch35.h
 * \brief transpose_tiling_with_nchwconv_arch35
 */
#ifndef _TRANSPOSE_TILING_WITH_NCHWCONV_ARCH35_H_
#define _TRANSPOSE_TILING_WITH_NCHWCONV_ARCH35_H_

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <set>
#include <vector>

#include "util/math_util.h"
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"
#include "transpose_tiling_base.h"
#include "transpose_tiling_arch35.h"


namespace optiling {
namespace TransposeWithVCONV {

BEGIN_TILING_DATA_DEF(CoreSplitPara)
TILING_DATA_FIELD_DEF(int64_t, AlignBlockFactor);
TILING_DATA_FIELD_DEF(int64_t, BlockFactor);
TILING_DATA_FIELD_DEF(int64_t, BlockCount);
TILING_DATA_FIELD_DEF(int64_t, AlignBlockTailFactor);
TILING_DATA_FIELD_DEF(int64_t, BlockTailFactor);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(CoreSplitParaOp, CoreSplitPara);


BEGIN_TILING_DATA_DEF(UbSplitPara)
TILING_DATA_FIELD_DEF(int64_t, MainCoreUbAlignFactor); //主核数处理的rAlignBlockFactor内r 方向的block 个数，ub能放下的r方向的block个数
TILING_DATA_FIELD_DEF(int64_t, MainCoreUbFactor);//主核数处理的rAlignBlockFactor内r的长度，ub能放下的r的长度
TILING_DATA_FIELD_DEF(int64_t, MainCoreUbCount); //主核处理的数据切分的ub 块数，主核处理的rBlockFactor 要分几次ub
TILING_DATA_FIELD_DEF(int64_t, MainCoreTailUbAlignFactor);// 主核 最后一次ub处理的rAlignBlockFactor内的block个数
TILING_DATA_FIELD_DEF(int64_t, MainCoreTailUbFactor);//主核 最后一次ub处理的rAlignBlockFactor内的
TILING_DATA_FIELD_DEF(int64_t, TailCoreUbAlignFactor); //尾核数处理的rAlignBlockTailFactor内r 方向的block 个数，ub能放下的r方向的block个数
TILING_DATA_FIELD_DEF(int64_t, TailCoreUbFactor); //尾核数处理的rAlignBlockTailFactor内r 的长度，ub能放下的r的长度
TILING_DATA_FIELD_DEF(int64_t, TailCoreUbCount); //尾核处理的数据切分的ub 块数，主核处理的rBlockTailFactor要分几次ub
TILING_DATA_FIELD_DEF(int64_t, TailCoreTailUbAlignFactor);// 尾核 最后一次ub处理的rAlignBlockTailFactor内的block个数
TILING_DATA_FIELD_DEF(int64_t, TailCoreTailUbFactor);// 尾核 最后一次ub处理的rAlignBlockTailFactor内的r
// TILING_DATA_FIELD_DEF(int64_t, cMainCoreUbAlignFactor); //主核数处理的cAlignBlockFactor内c 方向的block 个数，ub能放下的c方向的block个数
// TILING_DATA_FIELD_DEF(int64_t, cMainCoreUbFactor);//主核数处理的cAlignBlockFactor内r的长度，ub能放下的c的长度
// TILING_DATA_FIELD_DEF(int64_t, cMainCoreUbCount); //主核处理的数据切分的ub 块数，主核处理的cBlockFactor 要分几次ub
// TILING_DATA_FIELD_DEF(int64_t, cMainCoreTailUbAlignFactor);// 主核 最后一次ub处理的cAlignBlockFactor内的block个数
// TILING_DATA_FIELD_DEF(int64_t, cMainCoreTailUbFactor);//主核 最后一次ub处理的cAlignBlockFactor内的
// TILING_DATA_FIELD_DEF(int64_t, cTailCoreUbAlignFactor); //尾核数处理的cAlignBlockTailFactor内c方向的block 个数，ub能放下的c方向的block个数
// TILING_DATA_FIELD_DEF(int64_t, cTailCoreUbFactor); //尾核数处理的cAlignBlockTailFactor内c 的长度，ub能放下的 c的长度
// TILING_DATA_FIELD_DEF(int64_t, cTailCoreUbCount); //尾核处理的数据切分的ub 块数，主核处理的cBlockTailFactor要分几次ub
// TILING_DATA_FIELD_DEF(int64_t, cTailCoreTailUbAlignFactor);// 尾核 最后一次ub处理的cAlignBlockTailFactor内的block个数
// TILING_DATA_FIELD_DEF(int64_t, cTailCoreTailUbFactor);// 尾核 最后一次ub处理的cAlignBlockTailFactor内的c的长度
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(UbSplitParaOp, UbSplitPara);


BEGIN_TILING_DATA_DEF(TransposeVCONVTilingData)
TILING_DATA_FIELD_DEF(int64_t, availableUbSize);
TILING_DATA_FIELD_DEF(int64_t, usedCoreNum);
TILING_DATA_FIELD_DEF(int64_t, mainCoreComputeLoopCount);
TILING_DATA_FIELD_DEF(int64_t, tailCoreComputeLoopCount);
TILING_DATA_FIELD_DEF(int64_t, rLen);
TILING_DATA_FIELD_DEF(int64_t, cLen);
TILING_DATA_FIELD_DEF(int64_t, rTransElem);
TILING_DATA_FIELD_DEF(int64_t, cTransElem);
TILING_DATA_FIELD_DEF(int64_t, rAlignBlock);
TILING_DATA_FIELD_DEF(int64_t, cAlignBlock);
TILING_DATA_FIELD_DEF(int64_t, rAlignBlockElem);
TILING_DATA_FIELD_DEF(int64_t, cAlignBlockElem);
TILING_DATA_FIELD_DEF(bool, isRSplit);
TILING_DATA_FIELD_DEF(bool, isRCSplit);
TILING_DATA_FIELD_DEF_STRUCT(CoreSplitPara, rSplitPara);
TILING_DATA_FIELD_DEF_STRUCT(CoreSplitPara, cSplitPara);
TILING_DATA_FIELD_DEF_STRUCT(UbSplitPara, rUbSplitPara);
TILING_DATA_FIELD_DEF_STRUCT(UbSplitPara, cUbSplitPara);

END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(Transpose_10007, TransposeVCONVTilingData);

struct PlatInfo {
    int64_t coreNum = 0;
    int64_t ubSize = 0;
};

struct BasicInfo {
    int64_t availableUbSize;
    int64_t usedCoreNum;
    int64_t mainCoreComputeLoopCount; // 三步循环次数
    int64_t tailCoreComputeLoopCount; // 三步循环次数
    int64_t rLen; //合轴后r的长度
    int64_t cLen; //合轴后c的长度
    int64_t rTransElem;
    int64_t cTransElem;
    int64_t rAlignBlock; //r block对齐的长度 单位block
    int64_t cAlignBlock; //c block对齐的长度 单位block
    int64_t rAlignBlockElem; // r的长度对齐后的长度
    int64_t cAlignBlockElem; // c的长度对齐后的长度
    bool isRSplit = false;// r分 核
    bool isRCSplit = false;//r 分 核 c分ub
};

struct CoreSplitInfo {
    //r 方向
    int64_t AlignBlockFactor;     //主核处理的 r方向的 block 数
    int64_t BlockFactor;          //主核处理的 r方向的长度
    int64_t BlockCount;           //r分核的核数
    int64_t AlignBlockTailFactor; //尾核处理的 r方向的 block 数
    int64_t BlockTailFactor;      //尾核处理的 r方向的长度
    // c 方向
    // int64_t cAlignBlockFactor;
    // int64_t cBlockFactor;
    // int64_t cBlockCount;
    // int64_t cAlignBlockTailFactor;
    // int64_t cBlockTailFactor;
};

struct UbParamInfo {
    // 主核
    int64_t MainCoreUbAlignFactor; //主核数处理的rAlignBlockFactor内r 方向的block 个数，ub能放下的r方向的block个数
    int64_t MainCoreUbFactor;//主核数处理的rAlignBlockFactor内r的长度，ub能放下的r的长度
    int64_t MainCoreUbCount; //主核处理的数据切分的ub 块数，主核处理的rBlockFactor 要分几次ub
    int64_t MainCoreTailUbAlignFactor;// 主核 最后一次ub处理的rAlignBlockFactor内的block个数
    int64_t MainCoreTailUbFactor;//主核 最后一次ub处理的rAlignBlockFactor内的r的长度
    //尾核
    int64_t TailCoreUbAlignFactor; //尾核数处理的rAlignBlockTailFactor内r 方向的block 个数，ub能放下的r方向的block个数
    int64_t TailCoreUbFactor; //尾核数处理的rAlignBlockTailFactor内r 的长度，ub能放下的r的长度
    int64_t TailCoreUbCount; //尾核处理的数据切分的ub 块数，主核处理的rBlockTailFactor要分几次ub
    int64_t TailCoreTailUbAlignFactor;// 尾核 最后一次ub处理的rAlignBlockTailFactor内的block个数
    int64_t TailCoreTailUbFactor;// 尾核 最后一次ub处理的rAlignBlockTailFactor内的r的长度

    // // 主核
    // int64_t cMainCoreUbAlignFactor; //主核数处理的cAlignBlockFactor内c 方向的block 个数，ub能放下的c方向的block个数
    // int64_t cMainCoreUbFactor;//主核数处理的cAlignBlockFactor内r的长度，ub能放下的c的长度
    // int64_t cMainCoreUbCount; //主核处理的数据切分的ub 块数，主核处理的cBlockFactor 要分几次ub
    // int64_t cMainCoreTailUbAlignFactor;// 主核 最后一次ub处理的cAlignBlockFactor内的block个数
    // int64_t cMainCoreTailUbFactor;//主核 最后一次ub处理的cAlignBlockFactor内的c的长度
    // //尾核
    // int64_t cTailCoreUbAlignFactor; //尾核数处理的cAlignBlockTailFactor内c方向的block 个数，ub能放下的c方向的block个数
    // int64_t cTailCoreUbFactor; //尾核数处理的cAlignBlockTailFactor内c 的长度，ub能放下的 c的长度
    // int64_t cTailCoreUbCount; //尾核处理的数据切分的ub 块数，主核处理的cBlockTailFactor要分几次ub
    // int64_t cTailCoreTailUbAlignFactor;// 尾核 最后一次ub处理的cAlignBlockTailFactor内的block个数
    // int64_t cTailCoreTailUbFactor;// 尾核 最后一次ub处理的cAlignBlockTailFactor内的c的长度
    // bool moveFlag;
};

class TransposeVCONVTiling
{
public:
    explicit TransposeVCONVTiling(gert::TilingContext* context,
                                  const PlatInfo& platInfo,
                                  const ShapeInfo& shapeInfo)
        : context_(context), platInfo_(platInfo), shapeInfo_(shapeInfo){};
    ge::graphStatus DoTiling();
private:
    void CalcBasiceInfo();
    void CalcRSplitInfo();
    void CalcCSplitInfo();
    void CalcBlockAndUbSplitInfo();
    void CalcCFullLoadRUbSplitInfo();
    void CalcRFullLoadCUbSplitInfo();
    void CalcRCNotFullLoadUbSplitInfo();
    void WriteTilingData();
    void FillBlockPara(CoreSplitPara& coreSplitPara, CoreSplitInfo& corePara);
    void FillUbPara(UbSplitPara& ubSplitPara, UbParamInfo& ubPara);
    void PrintTilingData();
    ge::graphStatus SetTilingKeyAndCore();
private:
    gert::TilingContext* context_ = nullptr;
    int64_t tilingKey_;
    PlatInfo platInfo_;
    ShapeInfo shapeInfo_;
    BasicInfo basicInfo_;
    UbParamInfo rUbParamInfo_;
    UbParamInfo cUbParamInfo_;
    CoreSplitInfo rCoreSplitInfo_;
    CoreSplitInfo cCoreSplitInfo_;
    TransposeVCONVTilingData tiling_;
};


} //
} //namespace optiling
#endif