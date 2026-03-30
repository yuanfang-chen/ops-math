/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 */

/*!
 * \file div_v3_tiling_data.h
 * \brief DivV3 tiling data struct, passed from host to kernel
 */

#ifndef DIV_V3_TILING_DATA_H_
#define DIV_V3_TILING_DATA_H_

struct DivV3TilingData {
    int64_t smallCoreDataNum;
    int64_t bigCoreDataNum;
    int64_t finalBigTileNum;
    int64_t finalSmallTileNum;
    int64_t tileDataNum;
    int64_t smallTailDataNum;
    int64_t bigTailDataNum;
    int64_t tailBlockNum;
    int64_t divMode;
};

#endif // DIV_V3_TILING_DATA_H_
