/**
* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file top_k_v2_tiling.h
 * \brief top_k_v2 ac tiling impl
 */
#ifndef OPS_BUILT_IN_OP_TILING_RUNTIME_TOP_K_V2_H
#define OPS_BUILT_IN_OP_TILING_RUNTIME_TOP_K_V2_H

#include "register/op_def_registry.h"
#include "op_host/tiling_base.h" // 从tiling/tiling_base 修改而来
//#include "register/op_compile_info_base.h"
#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"
#include "register/tilingdata_base.h"
//#include "op_tiling_util.h"  // 测试是否删除
//#include "runtime2_util.h"
//#include "auto_tiling_rt2.h"
namespace optiling {
BEGIN_TILING_DATA_DEF(TopKV2TilingDataSimd)
    TILING_DATA_FIELD_DEF(int32_t, isLargest);
    TILING_DATA_FIELD_DEF(int32_t, isSort);
    TILING_DATA_FIELD_DEF(uint32_t, sortLoopTimes);
    TILING_DATA_FIELD_DEF(uint32_t, unsortedDimParallel);
    TILING_DATA_FIELD_DEF(uint32_t, unsortedDimNum);
    TILING_DATA_FIELD_DEF(uint32_t, lastDimNeedCore);
    TILING_DATA_FIELD_DEF(uint32_t, numTileDataSize);
    TILING_DATA_FIELD_DEF(uint32_t, platformCoreNum);
    TILING_DATA_FIELD_DEF(uint32_t, topkAcApiTmpBufferSize);
    TILING_DATA_FIELD_DEF(uint32_t, mergSortAcApiNeedBufferSize);
    TILING_DATA_FIELD_DEF(uint32_t, oneCoreRowNum);
    TILING_DATA_FIELD_DEF(uint32_t, batchNumInUb);
    TILING_DATA_FIELD_DEF(uint32_t, tailLoopBatchNum);
    TILING_DATA_FIELD_DEF(uint32_t, tailBatchNum);
    TILING_DATA_FIELD_DEF(uint32_t, tailTileNum);
    TILING_DATA_FIELD_DEF(uint32_t, modeType);
    TILING_DATA_FIELD_DEF(uint32_t, isInInt32Range);
    TILING_DATA_FIELD_DEF(int64_t, lastAxisNum);
    TILING_DATA_FIELD_DEF(int64_t, topKRealValue);
    TILING_DATA_FIELD_DEF(int64_t, lastDimTileNum);
    TILING_DATA_FIELD_DEF(int64_t, outputLastDimValue);
    TILING_DATA_FIELD_DEF(int64_t, lastDimTileNumTimes);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(TopKV2, TopKV2TilingDataSimd)
ge::graphStatus TopKV2TilingSimd(gert::TilingContext* context, int32_t maxCoreNum);
ge::graphStatus Tiling4TopKTik(gert::TilingContext* context);
ge::graphStatus Tiling4TopKDsl(gert::TilingContext* context);
ge::graphStatus TilingPrepareForTopKV2(gert::TilingParseContext* context);
struct TopKV2CompileInfo {
  int32_t core_num;
};
}
#endif  // OPS_BUILT_IN_OP_TILING_RUNTIME_TOP_K_V2_H
