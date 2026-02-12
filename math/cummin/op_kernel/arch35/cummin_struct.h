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

struct CumminNData{
    uint64_t ubLines;
    uint64_t splitM;
    uint64_t splitR; 
    uint64_t splitN; 
    uint64_t reservedLength; // N切分多次后，剩余数量
    uint64_t computeLength; //单次计算长度
    uint64_t regComputeTimes; //regTensor计算数量
    uint64_t regReservedComputeTimes; //regTensor计算数量
    
    uint64_t allocLength;
}

struct CumminRegbaseTilingData {
    uint64_t M;
    uint64_t R;
    uint64_t N;
    uint64_t MRows; // 每个核分配M
    uint64_t coreNum;
    uint64_t formerCore;
    uint64_t tailCore;
    CumminNData date;
    CumminNData formerData;
    CumminNData tailData;
    CumminNData lastData;
};
#pragma pack(pop)

#endif