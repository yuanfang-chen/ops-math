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

BEGIN_TILING_DATA_DEF(TransposeVCONVTilingData)
TILING_DATA_FIELD_DEF(int64_t, availableUbSize);
TILING_DATA_FIELD_DEF(int64_t, usedCoreNum);
TILING_DATA_FIELD_DEF(int64_t, mainCoreComputeLoopCount);
TILING_DATA_FIELD_DEF(int64_t, tailCoreComputeLoopCount);
TILING_DATA_FIELD_DEF(int64_t, nLen);
TILING_DATA_FIELD_DEF(int64_t, rLen);
TILING_DATA_FIELD_DEF(int64_t, cLen);
TILING_DATA_FIELD_DEF(int64_t, rTransElem);
TILING_DATA_FIELD_DEF(int64_t, cTransElem);
TILING_DATA_FIELD_DEF(int64_t, rAlignBlock);
TILING_DATA_FIELD_DEF(int64_t, cAlignBlock);
TILING_DATA_FIELD_DEF(int64_t, rAlignBlockElem);
TILING_DATA_FIELD_DEF(int64_t, cAlignBlockElem);
TILING_DATA_FIELD_DEF(bool, isRSplit);
TILING_DATA_FIELD_DEF(bool, isCSplit);
TILING_DATA_FIELD_DEF(bool, isRCSplit);
TILING_DATA_FIELD_DEF(bool, isNSplit);
TILING_DATA_FIELD_DEF(bool, isNRSplit);
TILING_DATA_FIELD_DEF(int64_t, nBlockFactor);
TILING_DATA_FIELD_DEF(int64_t, nBlockTailFactor);
TILING_DATA_FIELD_DEF(int64_t, wholeBlockDim);
TILING_DATA_FIELD_DEF(int64_t, tailBlockDim);
TILING_DATA_FIELD_DEF(int64_t, rAlignBlockFactor);
TILING_DATA_FIELD_DEF(int64_t, rBlockFactor);
TILING_DATA_FIELD_DEF(int64_t, rBlockCount);
TILING_DATA_FIELD_DEF(int64_t, rAlignBlockTailFactor);
TILING_DATA_FIELD_DEF(int64_t, rBlockTailFactor);
TILING_DATA_FIELD_DEF(int64_t, cAlignBlockFactor);
TILING_DATA_FIELD_DEF(int64_t, cBlockFactor);
TILING_DATA_FIELD_DEF(int64_t, cBlockCount);
TILING_DATA_FIELD_DEF(int64_t, cAlignBlockTailFactor);
TILING_DATA_FIELD_DEF(int64_t, cBlockTailFactor);
TILING_DATA_FIELD_DEF(int64_t, nrAlignBlockFactor);
TILING_DATA_FIELD_DEF(int64_t, nrBlockFactor);
TILING_DATA_FIELD_DEF(int64_t, nrBlockCount);
TILING_DATA_FIELD_DEF(int64_t, nrAlignBlockTailFactor);
TILING_DATA_FIELD_DEF(int64_t, nrBlockTailFactor);
TILING_DATA_FIELD_DEF(int64_t, rMainCoreUbAlignFactor); //主核数处理的rAlignBlockFactor内r 方向的block 个数，ub能放下的r方向的block个数
TILING_DATA_FIELD_DEF(int64_t, rMainCoreUbFactor);//主核数处理的rAlignBlockFactor内r的长度，ub能放下的r的长度
TILING_DATA_FIELD_DEF(int64_t, rMainCoreUbCount); //主核处理的数据切分的ub 块数，主核处理的rBlockFactor 要分几次ub
TILING_DATA_FIELD_DEF(int64_t, rMainCoreTailUbAlignFactor);// 主核 最后一次ub处理的rAlignBlockFactor内的block个数
TILING_DATA_FIELD_DEF(int64_t, rMainCoreTailUbFactor);//主核 最后一次ub处理的rAlignBlockFactor内的
TILING_DATA_FIELD_DEF(int64_t, rTailCoreUbAlignFactor); //尾核数处理的rAlignBlockTailFactor内r 方向的block 个数，ub能放下的r方向的block个数
TILING_DATA_FIELD_DEF(int64_t, rTailCoreUbFactor); //尾核数处理的rAlignBlockTailFactor内r 的长度，ub能放下的r的长度
TILING_DATA_FIELD_DEF(int64_t, rTailCoreUbCount); //尾核处理的数据切分的ub 块数，主核处理的rBlockTailFactor要分几次ub
TILING_DATA_FIELD_DEF(int64_t, rTailCoreTailUbAlignFactor);// 尾核 最后一次ub处理的rAlignBlockTailFactor内的block个数
TILING_DATA_FIELD_DEF(int64_t, rTailCoreTailUbFactor);// 尾核 最后一次ub处理的rAlignBlockTailFactor内的r
TILING_DATA_FIELD_DEF(int64_t, cMainCoreUbAlignFactor); //主核数处理的cAlignBlockFactor内c 方向的block 个数，ub能放下的c方向的block个数
TILING_DATA_FIELD_DEF(int64_t, cMainCoreUbFactor);//主核数处理的cAlignBlockFactor内r的长度，ub能放下的c的长度
TILING_DATA_FIELD_DEF(int64_t, cMainCoreUbCount); //主核处理的数据切分的ub 块数，主核处理的cBlockFactor 要分几次ub
TILING_DATA_FIELD_DEF(int64_t, cMainCoreTailUbAlignFactor);// 主核 最后一次ub处理的cAlignBlockFactor内的block个数
TILING_DATA_FIELD_DEF(int64_t, cMainCoreTailUbFactor);//主核 最后一次ub处理的cAlignBlockFactor内的
TILING_DATA_FIELD_DEF(int64_t, cTailCoreUbAlignFactor); //尾核数处理的cAlignBlockTailFactor内c方向的block 个数，ub能放下的c方向的block个数
TILING_DATA_FIELD_DEF(int64_t, cTailCoreUbFactor); //尾核数处理的cAlignBlockTailFactor内c 的长度，ub能放下的 c的长度
TILING_DATA_FIELD_DEF(int64_t, cTailCoreUbCount); //尾核处理的数据切分的ub 块数，主核处理的cBlockTailFactor要分几次ub
TILING_DATA_FIELD_DEF(int64_t, cTailCoreTailUbAlignFactor);// 尾核 最后一次ub处理的cAlignBlockTailFactor内的block个数
TILING_DATA_FIELD_DEF(int64_t, cTailCoreTailUbFactor);// 尾核 最后一次ub处理的cAlignBlockTailFactor内的c的长度
TILING_DATA_FIELD_DEF(bool, moveFlag);// 判断能否连续搬入，如果r分ub, 为True, 如果c分ub，为False
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(Transpose_10007, TransposeVCONVTilingData);
REGISTER_TILING_DATA_CLASS(Transpose_10008, TransposeVCONVTilingData);

struct PlatInfo {
    int64_t coreNum = 0;
    int64_t ubSize = 0;
};

struct BasicInfo {
    int64_t availableUbSize;
    int64_t usedCoreNum;
    int64_t mainCoreComputeLoopCount = 1; // 三步循环次数
    int64_t tailCoreComputeLoopCount = 1; // 三步循环次数
    int64_t nLen = 1; //合轴后r的长度
    int64_t rLen = 1; //合轴后r的长度
    int64_t cLen = 1; //合轴后c的长度
    int64_t rTransElem;
    int64_t cTransElem;
    int64_t rAlignBlock; //r block对齐的长度 单位block
    int64_t cAlignBlock; //c block对齐的长度 单位block
    int64_t rAlignBlockElem; // r的长度对齐后的长度
    int64_t cAlignBlockElem; // c的长度对齐后的长度
    bool isRSplit = false;// r分 核
    bool isCSplit = false;// c分 核
    bool isRCSplit = false;//r 分 核 c分ub
    bool isNSplit = false;
    bool isNRSplit = false;
};

struct CoreSplitInfo {
    //n 
    int64_t nBlockFactor = 1;
    int64_t nBlockTailFactor = 1;
    int64_t wholeBlockDim = 1;
    int64_t tailBlockDim = 1;
    //r 方向
    int64_t rAlignBlockFactor;     //主核处理的 r方向的 block 数
    int64_t rBlockFactor;          //主核处理的 r方向的长度
    int64_t rBlockCount;           //r分核的核数
    int64_t rAlignBlockTailFactor; //尾核处理的 r方向的 block 数
    int64_t rBlockTailFactor;      //尾核处理的 r方向的长度
    // c 方向
    int64_t cAlignBlockFactor;
    int64_t cBlockFactor;
    int64_t cBlockCount;
    int64_t cAlignBlockTailFactor;
    int64_t cBlockTailFactor;

    // nr 方向
    int64_t nrAlignBlockFactor; // 主核处理的nr的Block长度
    int64_t nrBlockFactor;
    int64_t nrBlockCount;//nr分多少核
    int64_t nrAlignBlockTailFactor;// 尾核处理的Block长度
    int64_t nrBlockTailFactor;

};

struct UbParamInfo {
    // 主核
    int64_t rMainCoreUbAlignFactor; //主核数处理的rAlignBlockFactor内r 方向的block 个数，ub能放下的r方向的block个数
    int64_t rMainCoreUbFactor;//主核数处理的rAlignBlockFactor内r的长度，ub能放下的r的长度
    int64_t rMainCoreUbCount; //主核处理的数据切分的ub 块数，主核处理的rBlockFactor 要分几次ub
    int64_t rMainCoreTailUbAlignFactor;// 主核 最后一次ub处理的rAlignBlockFactor内的block个数
    int64_t rMainCoreTailUbFactor;//主核 最后一次ub处理的rAlignBlockFactor内的r的长度
    //尾核
    int64_t rTailCoreUbAlignFactor; //尾核数处理的rAlignBlockTailFactor内r 方向的block 个数，ub能放下的r方向的block个数
    int64_t rTailCoreUbFactor; //尾核数处理的rAlignBlockTailFactor内r 的长度，ub能放下的r的长度
    int64_t rTailCoreUbCount; //尾核处理的数据切分的ub 块数，主核处理的rBlockTailFactor要分几次ub
    int64_t rTailCoreTailUbAlignFactor;// 尾核 最后一次ub处理的rAlignBlockTailFactor内的block个数
    int64_t rTailCoreTailUbFactor;// 尾核 最后一次ub处理的rAlignBlockTailFactor内的r的长度

    // 主核
    int64_t cMainCoreUbAlignFactor; //主核数处理的cAlignBlockFactor内c 方向的block 个数，ub能放下的c方向的block个数
    int64_t cMainCoreUbFactor;//主核数处理的cAlignBlockFactor内r的长度，ub能放下的c的长度
    int64_t cMainCoreUbCount; //主核处理的数据切分的ub 块数，主核处理的cBlockFactor 要分几次ub
    int64_t cMainCoreTailUbAlignFactor;// 主核 最后一次ub处理的cAlignBlockFactor内的block个数
    int64_t cMainCoreTailUbFactor;//主核 最后一次ub处理的cAlignBlockFactor内的c的长度
    //尾核
    int64_t cTailCoreUbAlignFactor; //尾核数处理的cAlignBlockTailFactor内c方向的block 个数，ub能放下的c方向的block个数
    int64_t cTailCoreUbFactor; //尾核数处理的cAlignBlockTailFactor内c 的长度，ub能放下的 c的长度
    int64_t cTailCoreUbCount; //尾核处理的数据切分的ub 块数，主核处理的cBlockTailFactor要分几次ub
    int64_t cTailCoreTailUbAlignFactor;// 尾核 最后一次ub处理的cAlignBlockTailFactor内的block个数
    int64_t cTailCoreTailUbFactor;// 尾核 最后一次ub处理的cAlignBlockTailFactor内的c的长度
    bool moveFlag;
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
    void CalcTilingStrategyForNRC();
    void CalcCFullLoadRUbSplitInfo();
    void CalcRFullLoadCUbSplitInfo();
    void CalcRCNotFullLoadUbSplitInfo();
    void WriteTilingData();
    void PrintTilingData();
    ge::graphStatus SetTilingKeyAndCore();
private:
    gert::TilingContext* context_ = nullptr;
    int64_t tilingKey_;
    PlatInfo platInfo_;
    ShapeInfo shapeInfo_;
    BasicInfo basicInfo_;
    UbParamInfo ubParamInfo_;
    CoreSplitInfo coreSplitInfo_;
    TransposeVCONVTilingData tiling_;
};


} //
} //namespace optiling
#endif