/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file cummin_struct.h
 * \brief cummin tiling data
 */

#ifndef CUMMIN_STRUCT_H
#define CUMMIN_STRUCT_H

#pragma pack(push, 8)
struct CumminSplitInfo{
    uint64_t isNLoad;   // N是否可以全载

    uint64_t splitR;    //分n次搬入
    uint64_t reservedR; //剩余搬入行数
    uint64_t computeR;  //单次搬入行数

    uint64_t reservedN;
    uint64_t splitN;
    uint64_t computeN; 

    uint64_t regComputeTimes; //regTensor计算次数
    uint64_t regReservedComputeTimes; //当剩余N时regTensor计算次数
}
struct CumminRegbaseTilingData {
    uint64_t M;
    uint64_t R;
    uint64_t N;
    uint64_t MRows;
    uint64_t formerCore;
    uint64_t tailCore;
    uint64_t corenum;
    uint64_t reservedRows;

    uint64_t splitM;
    uint64_t computeM;
    uint64_t ReservedM;

    uint64_t computeLengthFormer; //单次计算长度
    uint64_t allocLengthFormer;  //单词计算分配空间长度

    uint64_t computeLengthTail; //单次计算长度
    uint64_t allocLengthTail;  //单词计算分配空间长度

    CumminSplitInfo ProcessInfo;
    CumminSplitInfo formerCoreInfo;
    CumminSplitInfo tailCoreInfo;
};
#pragma pack(pop)

#endif