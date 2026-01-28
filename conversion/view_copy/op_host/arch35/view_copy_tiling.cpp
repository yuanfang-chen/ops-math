/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License")
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file view_copy_tiling.cpp
 * \brief
 */

#include "log/log.h"
#include "view_copy_tiling.h"
#include "view_copy_tiling_arch35.h"
#include "register/op_impl_registry.h"

using namespace ge;
namespace {
const int32_t INDEX_INPUT_DST = 0;
const int32_t INDEX_INPUT_DST_SIZE = 1;
const int32_t INDEX_INPUT_DST_STRIDE = 2;
const int32_t INDEX_INPUT_DST_OFFSET = 3;
const int32_t INDEX_INPUT_SRC_SIZE = 5;
const int32_t INDEX_INPUT_SRC_STRIDE = 6;
const int32_t INDEX_INPUT_SRC_OFFSET = 7;
const int32_t BYTE_PER_DATA_8 = 8;
const int32_t BYTE_PER_DATA_4 = 4;
const int32_t BYTE_PER_DATA_2 = 2;
const int32_t BYTE_PER_DATA_1 = 1;
const int32_t UB_USED = 400;
const int32_t BLOCK = 32;
const int32_t UB_SEGMENT = 1024;
const int32_t TILING_MODE_BATCH_SET_AS = 1;
const int32_t TILING_MODE_BATCH_DATA_MOVE = 2;
const int32_t TILING_MODE_MIX = 3;
const int32_t TILING_MODE_SINGLE_DATA_MOVE = 4;
const int32_t TILING_MODE_SINGLE_SET_AS = 5;
const int32_t TILING_MODE_TRANS = 6;
const int32_t TILING_MODE_CONV = 7;
const int32_t TILING_MODE_PARTIAL_TRANS = 8;
const int32_t TILING_MODE_THREE_DIMS_BATCH_DATA_MOVE = 9;
const int32_t TILING_MODE_THREE_DIMS_BATCH_DATA_MOVE_WITH_TAIL = 10;
const int32_t TILING_MODE_FOUR_DIMS_BATCH_DATA_MOVE = 11;
const int32_t TILING_MODE_FOUR_DIMS_BATCH_DATA_MOVE_WITH_TAIL = 12;
const int32_t MODE_STRIDE = 20;
const int32_t STRIDE_LIMIT = 65535;
const int32_t DIM_ZERO = 0;
const int32_t DIM_ONE = 1;
const int32_t DIM_TWO = 2;
const int32_t DIM_THREE = 3;
const int32_t DIM_FOUR = 4;
const int32_t CONV_LEN = 16;
const int32_t MAX_NBURST = 4095;
const int32_t PARTIALTRANS_LIMIT = 12288;
const int32_t TRANS_LIMIT = 8192;
const int32_t SMALL_UB_SIZE = 196608;

int64_t GetCeilInt(int64_t value1, int64_t value2) {
  if (value2 == 0) {
    return value2;
  }
  return (value1 + value2 - 1) / value2;
}

int64_t GetDiv(int64_t value1, int64_t value2) {
  if (value2 == 0) {
    return value2;
  }
  return value1 / value2;
}

bool CheckStride(int64_t byte_per_data, int64_t size_dim_three,
                 int64_t stride)
{
  return (stride >= size_dim_three && stride - size_dim_three < STRIDE_LIMIT * BLOCK / byte_per_data);
}

int64_t GetBytePerData(const ge::DataType& dtype) {
  if (dtype == ge::DT_FLOAT || dtype == ge::DT_INT32 || dtype == ge::DT_UINT32) {
    return BYTE_PER_DATA_4;
  }
  if (dtype == ge::DT_UINT8 || dtype == ge::DT_INT8 || dtype == ge::DT_BOOL) {
    return BYTE_PER_DATA_1;
  }
  if (dtype == ge::DT_FLOAT16 || dtype == ge::DT_INT16 || dtype == ge::DT_UINT16 || dtype == ge::DT_BF16) {
    return BYTE_PER_DATA_2;
  }
  return BYTE_PER_DATA_8;
}

template <typename T>
ge::graphStatus GetVectorValue(const gert::TilingContext* context, std::vector<int64_t> &dst_size_vec,
                    std::vector<int64_t> &dst_stride_vec, int64_t &dst_offset, int64_t dst_size_len) {
  const gert::Tensor* dst_size_tensor = context->GetInputTensor(INDEX_INPUT_DST_SIZE);
  const gert::Tensor* dst_stride_tensor = context->GetInputTensor(INDEX_INPUT_DST_STRIDE);
  const gert::Tensor* dst_offset_tensor = context->GetInputTensor(INDEX_INPUT_DST_OFFSET);

  OP_CHECK_NULL_WITH_CONTEXT(context, dst_size_tensor);
  OP_CHECK_NULL_WITH_CONTEXT(context, dst_stride_tensor);
  OP_CHECK_NULL_WITH_CONTEXT(context, dst_offset_tensor);
  const T* dst_size_val = dst_size_tensor->GetData<T>();
  const T* dst_stride_val = dst_stride_tensor->GetData<T>();
  const T* dst_offset_val = dst_offset_tensor->GetData<T>();
  OP_CHECK_IF(dst_size_val == nullptr || dst_stride_val == nullptr || dst_offset_val == nullptr,
    OP_LOGE(context->GetNodeName(), 
    "dst_size_val or dst_stride_val or dst_offset_val is null."), return ge::GRAPH_FAILED);

  for (int i = 0; i < dst_size_len; ++i) {
    dst_size_vec.push_back(dst_size_val[i]);
    dst_stride_vec.push_back(dst_stride_val[i]);
  }

  dst_offset = dst_offset_val[0];
  return ge::GRAPH_SUCCESS;
}

std::pair<int64_t, int64_t> CalIndex(std::vector<int64_t> &max_rep, int64_t dim) {
  int64_t max_rep_time = 0;
  int64_t rep_times_index = 0;
  int64_t rep_block_index = 1;
  for (int i = 0; i < dim; ++i) {
    for (int j = 0; j < dim; ++j) {
      if (i != j && (max_rep[i * DIM_THREE] * max_rep[j * DIM_THREE + 1] >= max_rep_time)) {
        max_rep_time = max_rep[i * DIM_THREE] * max_rep[j * DIM_THREE + 1];
        rep_times_index = i;
        rep_block_index = j;
      }
    }
  }
  return std::make_pair(rep_times_index, rep_block_index);
}
}

namespace optiling {
static ge::graphStatus ViewCopyTiling(gert::TilingContext* context) {
  OP_LOGD(context->GetNodeName(), "ViewCopyTiling running begin.");
  // get compile info.
  const auto compile_info = static_cast<const ViewCopyCompileInfo*>(context->GetCompileInfo());
  OP_CHECK_NULL_WITH_CONTEXT(context, compile_info);
  
  return ViewCopyTilingForAscendC(context);
}

ge::graphStatus TilingPrepareViewCopyForAscendC(gert::TilingParseContext *context)
{
    OP_LOGD(context->GetNodeName(), "TilingPrepareViewCopyForAscendC entering.");
    auto compileInfo = context->GetCompiledInfo<ViewCopyCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->CoreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF((compileInfo->CoreNum <= 0),
                    OP_LOGE(context->GetNodeName(), "Failed to core num."),
                    return ge::GRAPH_FAILED);
    uint64_t ubSize;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    compileInfo->ubSize = static_cast<int64_t>(ubSize);
    OP_CHECK_IF((compileInfo->ubSize <= 0),
                    OP_LOGE(context->GetNodeName(), "Failed to get ub size."),
                    return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPrepare4ViewCopy(gert::TilingParseContext* context) {
  OP_LOGD(context->GetNodeName(), "TilingPrepareForViewCopy running.");
  auto compile_info = context->GetCompiledInfo<ViewCopyCompileInfo>();
  OP_CHECK_NULL_WITH_CONTEXT(context, compile_info);
  return TilingPrepareViewCopyForAscendC(context);
}

IMPL_OP_OPTILING(ViewCopy)
    .TilingInputsDataDependency({INDEX_INPUT_DST_SIZE, INDEX_INPUT_DST_STRIDE, INDEX_INPUT_DST_OFFSET,
                           INDEX_INPUT_SRC_SIZE, INDEX_INPUT_SRC_STRIDE, INDEX_INPUT_SRC_OFFSET})
    .Tiling(ViewCopyTiling)
    .TilingParse<ViewCopyCompileInfo>(TilingPrepare4ViewCopy);
}