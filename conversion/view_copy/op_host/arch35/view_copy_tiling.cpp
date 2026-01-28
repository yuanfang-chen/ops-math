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

int64_t GetDivRem(int64_t value1, int64_t value2) {
  if (value2 == 0) {
    return value2;
  }
  return value1 % value2;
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

int64_t GetMaxData(int64_t avail_ub_size, int64_t byte_per_data, int64_t data_each_block) {
  int64_t max_data = GetDiv((avail_ub_size - UB_USED), byte_per_data);
  max_data = GetDiv(max_data, data_each_block) * data_each_block;
  return max_data;
}

int64_t GetMaxDataAlign(int64_t avail_ub_size, int64_t move_per_task, int64_t total_per_task, int64_t byte_per_data) {
  int64_t max_align = GetDiv((avail_ub_size - UB_USED), byte_per_data * (move_per_task + total_per_task));
  return max_align;
}

int64_t GetMaxDataAlignConv(int64_t avail_ub_size, int64_t move_per_task, int64_t total_per_task) {
  int64_t max_align = GetDiv((avail_ub_size - UB_USED),
                             BLOCK * BLOCK * (move_per_task + total_per_task));
  return max_align;
}

int64_t GetDataAlignConv(int64_t all_num, int64_t core_num, int64_t max_align, int64_t data_each_block) {
  int64_t data_num = GetDiv(all_num, CONV_LEN);
  int64_t data_align = GetCeilInt(data_num, core_num * data_each_block);
  if (data_align > max_align) {
    return max_align;
  }
  return data_align;
}

int64_t GetDataAlignFullCore(int64_t times, int64_t all_num, int64_t max_align, int64_t core_num) {
  int64_t task_per_core = GetCeilInt(all_num, core_num);
  int64_t data_align = GetCeilInt(task_per_core, times) * times;
  if (data_align > max_align) {
    data_align = GetDiv(max_align, times) * times;
  }
  return data_align;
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

void CalRunningCaseSingleDataMove(optiling::ViewCopyTilingParams* tiling_params, int64_t max_data,
                                  int64_t all_num, int64_t data_each_block) {
  tiling_params->data_align = 1;
  tiling_params->tiling_mode = TILING_MODE_SINGLE_DATA_MOVE;
  tiling_params->task_num = all_num;
  tiling_params->batch_size = max_data;
  tiling_params->src_move_size = tiling_params->move_per_task;
  tiling_params->dst_move_size = tiling_params->total_per_task;
  tiling_params->batch_num = GetCeilInt(tiling_params->move_per_task, tiling_params->batch_size);
  tiling_params->tail_move_num = GetDivRem(tiling_params->move_per_task, tiling_params->batch_size);
  tiling_params->move_rep_time_src = GetDiv(tiling_params->batch_size, data_each_block);
  tiling_params->move_rep_time_src_tail = GetDiv(tiling_params->tail_move_num, data_each_block);
}

void CalRunningCaseBatchDataMove(optiling::ViewCopyTilingParams* tiling_params, int64_t data_align,
                                 int64_t all_num, int64_t data_each_block) {
  tiling_params->move_rep_time_dst = GetCeilInt(data_align , MAX_NBURST) - 1;
  tiling_params->data_align = data_align - tiling_params->move_rep_time_dst * MAX_NBURST;
  tiling_params->batch_num = tiling_params->move_per_task * MAX_NBURST;
  tiling_params->tiling_mode = TILING_MODE_BATCH_DATA_MOVE;
  tiling_params->task_num = GetCeilInt(all_num, data_align);
  tiling_params->src_move_size = data_align * tiling_params->move_per_task;
  tiling_params->dst_move_size = data_align * tiling_params->total_per_task;
  tiling_params->move_rep_time_src = GetDiv(tiling_params->src_move_size, data_each_block);
  tiling_params->move_burst = GetDiv(tiling_params->move_per_task, data_each_block);
  tiling_params->move_stride = GetDiv(tiling_params->total_per_task - tiling_params->move_per_task, data_each_block);
  tiling_params->tail_align = GetDivRem(all_num, data_align);
  if (tiling_params->tail_align != 0) {
    tiling_params->move_rep_time_src_tail = GetCeilInt(tiling_params->tail_align * tiling_params->move_per_task,
                                                       data_each_block);
    tiling_params->move_rep_time_dst_tail = GetCeilInt(tiling_params->tail_align , MAX_NBURST) - 1;
    tiling_params->tail_align = tiling_params->tail_align - tiling_params->move_rep_time_dst_tail * MAX_NBURST;
  }
}

void CalRunningCaseBatchSetAs(optiling::ViewCopyTilingParams* tiling_params, int64_t data_align,
                              int64_t all_num, int64_t data_each_block) {
  tiling_params->data_align = data_align;
  tiling_params->tiling_mode = TILING_MODE_BATCH_SET_AS;
  tiling_params->tail_align = GetDivRem(all_num, data_align);
  tiling_params->task_num = GetCeilInt(all_num, data_align);
  tiling_params->dst_move_size = data_align * tiling_params->total_per_task;
  tiling_params->src_move_size = data_align * tiling_params->move_per_task;
  tiling_params->move_rep_time_dst = GetDiv(tiling_params->dst_move_size, data_each_block);
  tiling_params->move_rep_time_src = GetDiv(tiling_params->src_move_size, data_each_block);
  tiling_params->tail_align = (tiling_params->tail_align == 0) ? data_align : tiling_params->tail_align;
  tiling_params->move_rep_time_dst_tail = GetCeilInt((tiling_params->tail_align - 1) * tiling_params->total_per_task + \
                                                     tiling_params->move_per_task, data_each_block);
  tiling_params->move_rep_time_src_tail = GetCeilInt(tiling_params->tail_align * tiling_params->move_per_task,
                                                     data_each_block);
}

void CalRunningCaseMix(optiling::ViewCopyTilingParams* tiling_params, int64_t max_data,
                       int64_t all_num, int64_t data_each_block) {
  tiling_params->data_align = 1;
  tiling_params->tiling_mode = TILING_MODE_MIX;
  tiling_params->task_num = all_num;
  tiling_params->batch_size = max_data;
  tiling_params->src_move_size = tiling_params->move_per_task;
  tiling_params->dst_move_size = data_each_block;
  tiling_params->batch_num = GetCeilInt(tiling_params->move_per_task, tiling_params->batch_size);
  tiling_params->tail_move_num = GetDivRem(tiling_params->move_per_task, tiling_params->batch_size);
  tiling_params->move_rep_time_src = GetDiv(tiling_params->batch_size, data_each_block);
  tiling_params->move_rep_time_src_tail = GetCeilInt(tiling_params->tail_move_num, data_each_block);
  tiling_params->move_burst = GetDiv(tiling_params->tail_move_num, data_each_block);
  tiling_params->left_num = GetDivRem(tiling_params->tail_move_num, data_each_block);
  int64_t byte_per_data = BLOCK / data_each_block;
  tiling_params->src_move_size_rep = 1;
  int64_t src_move_size_rep = GetDiv(tiling_params->batch_size,
                                     GetCeilInt(tiling_params->move_per_task,
                                                data_each_block) * data_each_block);
  tiling_params->move_rep_time_dst = tiling_params->tail_move_num * byte_per_data;
  tiling_params->move_stride_tail_src = 1;
  tiling_params->move_stride_dst = (tiling_params->total_per_task - tiling_params->move_per_task) * byte_per_data;
  if ((tiling_params->total_per_task - tiling_params->move_per_task) <
      STRIDE_LIMIT * BLOCK / byte_per_data && (src_move_size_rep > 1)) {
    tiling_params->src_move_size_rep = src_move_size_rep;
    tiling_params->src_move_size_rep = std::min(tiling_params->src_move_size_rep, static_cast<int64_t>(MAX_NBURST));
    tiling_params->move_stride_src = GetCeilInt(tiling_params->task_num, tiling_params->src_move_size_rep);
    tiling_params->move_stride_tail_src = tiling_params->task_num - (tiling_params->move_stride_src - 1) *
                                          tiling_params->src_move_size_rep;
  }
}

void CalRunningCaseSingleSetAs(optiling::ViewCopyTilingParams* tiling_params,
                               int64_t all_num, int64_t data_each_block) {
  tiling_params->data_align = 1;
  tiling_params->tiling_mode = TILING_MODE_SINGLE_SET_AS;
  tiling_params->task_num = all_num;
  tiling_params->src_move_size = data_each_block;
  tiling_params->dst_move_size = data_each_block;
  tiling_params->move_rep_time_src = 1;
}

void CalRunningCaseConv(optiling::ViewCopyTilingParams* tiling_params, int64_t all_num,
                        int64_t data_each_block, int64_t max_align, int64_t core_num) {
  tiling_params->tiling_mode = TILING_MODE_CONV;
  int64_t real_align = GetDataAlignConv(all_num, core_num, max_align, data_each_block);
  tiling_params->move_rep_time_dst = real_align * tiling_params->total_per_task;
  tiling_params->move_rep_time_src = real_align * tiling_params->move_per_task;
  tiling_params->data_align = data_each_block * tiling_params->move_rep_time_dst;
  tiling_params->left_num = GetDiv(tiling_params->data_align, tiling_params->total_per_task);
  tiling_params->batch_num = data_each_block * tiling_params->move_rep_time_src;
  tiling_params->src_move_size = CONV_LEN * tiling_params->batch_num;
  tiling_params->dst_move_size = CONV_LEN * tiling_params->data_align;
  int64_t all_num_div = GetDiv(all_num, CONV_LEN);
  tiling_params->batch_size = all_num_div * tiling_params->total_per_task;
  tiling_params->move_burst = all_num_div * tiling_params->move_per_task;
  tiling_params->task_num = GetDiv(tiling_params->batch_size, tiling_params->data_align);
  tiling_params->tail_align = GetDivRem(tiling_params->batch_size, tiling_params->data_align);
  tiling_params->tail_move_num = GetDiv(tiling_params->tail_align, tiling_params->total_per_task);
  tiling_params->move_rep_time_dst_tail = GetDiv(tiling_params->tail_align, data_each_block);
  tiling_params->move_stride = GetDivRem(tiling_params->tail_align, data_each_block);
}

void CalRunningCaseThreeDimsBatchDataMove(optiling::ViewCopyTilingParams* tiling_params,
                                          const std::vector<int64_t> &dst_size_vec,
                                          const std::vector<int64_t> &dst_stride_vec,
                                          const std::vector<int64_t> &src_stride_vec,
                                          int64_t byte_per_data,
                                          int64_t dim_long, int64_t mode) {
  int64_t avail_ub_size = tiling_params->move_rep_time_dst_tail;
  int64_t data_each_block = GetDiv(BLOCK, byte_per_data);
  OP_CHECK_IF(data_each_block == 0,
              OP_LOGE("CalRunningCaseThreeDimsBatchDataMove", "data_each_block can not br zero"),
              return);
  tiling_params->tiling_mode = dst_size_vec[DIM_TWO] % data_each_block ==0 ?
                               TILING_MODE_THREE_DIMS_BATCH_DATA_MOVE :
                               TILING_MODE_THREE_DIMS_BATCH_DATA_MOVE_WITH_TAIL;
  tiling_params->move_rep_time_src = GetDiv(dst_size_vec[DIM_TWO], data_each_block);
  int64_t once_size = tiling_params->move_rep_time_src * data_each_block * dst_size_vec[dim_long];
  int64_t once_size_tail = dst_size_vec[dim_long] * data_each_block;
  tiling_params->move_burst = dst_size_vec[dim_long];
  int64_t dst_size_vec_dim_last_align = tiling_params->move_rep_time_src * data_each_block;
  tiling_params->ub_offset = dst_size_vec_dim_last_align;
  tiling_params->ub_offset_tail = data_each_block;
  tiling_params->once_move_in = mode / DIM_THREE;
  tiling_params->once_move_out = mode % DIM_THREE;
  int64_t rep_times = GetCeilInt(once_size, avail_ub_size / byte_per_data);
  int64_t rep_times_tail = GetCeilInt(once_size_tail, avail_ub_size / byte_per_data);
  tiling_params->batch_size = tiling_params->move_burst * dst_size_vec_dim_last_align;
  tiling_params->tail_align = dst_size_vec[dim_long];
  tiling_params->tail_move_num = 1;
  tiling_params->rep_times = 1;
  if (rep_times > 1 || dst_size_vec[dim_long] > MAX_NBURST) {
    tiling_params->rep_move_burst = std::min(GetDiv(GetDiv(avail_ub_size, byte_per_data), dst_size_vec_dim_last_align),
                                             static_cast<int64_t>(MAX_NBURST));
    tiling_params->rep_times = GetCeilInt(dst_size_vec[dim_long], tiling_params->rep_move_burst);
    tiling_params->move_burst = dst_size_vec[dim_long] -
                                tiling_params->rep_move_burst * (tiling_params->rep_times -1);
    tiling_params->batch_size = tiling_params->rep_move_burst * dst_size_vec_dim_last_align;
  }
  if (rep_times_tail > 1 || dst_size_vec[dim_long] > MAX_NBURST) {
    tiling_params->move_rep_time_src_tail = std::min(avail_ub_size / byte_per_data / data_each_block,
                                                     static_cast<int64_t>(MAX_NBURST));
    tiling_params->tail_move_num = GetCeilInt(dst_size_vec[dim_long], tiling_params->move_rep_time_src_tail);
    tiling_params->tail_align = dst_size_vec[dim_long] -
                                tiling_params->move_rep_time_src_tail * (tiling_params->tail_move_num - 1);
    tiling_params->batch_size = std::max(tiling_params->batch_size, 
                                         tiling_params->move_rep_time_src_tail * data_each_block);
  }  
  tiling_params->dst_move_size_rep = dst_stride_vec[dim_long] * tiling_params->rep_move_burst;
  tiling_params->src_move_size_rep = src_stride_vec[dim_long] * tiling_params->rep_move_burst;
  tiling_params->left_num = dst_size_vec[DIM_TWO] - data_each_block;
  tiling_params->move_stride_src = GetDiv(src_stride_vec[dim_long] - dst_size_vec_dim_last_align, data_each_block);
  tiling_params->move_stride_dst = GetDiv(dst_stride_vec[dim_long] - dst_size_vec_dim_last_align, data_each_block);
  tiling_params->move_stride_tail_src = GetDiv(src_stride_vec[dim_long] - data_each_block, data_each_block);
  tiling_params->move_stride_tail_dst = GetDiv(dst_stride_vec[dim_long] - data_each_block, data_each_block);
  tiling_params->task_num = dst_size_vec[1 - dim_long];
  tiling_params->src_move_size = src_stride_vec[1 - dim_long];
  tiling_params->dst_move_size = dst_stride_vec[1 - dim_long];
  tiling_params->offset_src = src_stride_vec[dim_long];
  tiling_params->offset_dst = dst_stride_vec[dim_long];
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

std::pair<int64_t, int64_t> CalRunningInfoViewCopySelectDim(optiling::ViewCopyTilingParams* tiling_params,
                                                            const ge::DataType &dst_data_type,
                                                            const std::vector<int64_t> &dst_size_vec,
                                                            const std::vector<int64_t> &src_stride_vec,
                                                            const std::vector<int64_t> &dst_stride_vec,
                                                            std::vector<int64_t> &max_vector) {
  int64_t dim_len = dst_size_vec.size();
  int64_t avail_ub_size = tiling_params->move_rep_time_dst_tail;
  int64_t byte_per_data = GetBytePerData(dst_data_type);
  int64_t data_each_block = GetDiv(BLOCK, byte_per_data);
  int64_t once_size = data_each_block == 0 ?
                    dst_size_vec[dim_len - 1] :
                    (dst_size_vec[dim_len - 1] / data_each_block) * data_each_block;
  int64_t avail_ub_size_align = GetDiv(avail_ub_size / byte_per_data, once_size);
  int64_t rep_times = 1;
  int64_t ub_rep_times = 0;
  int64_t mode_i = 0;
  int64_t rep_block = 0;
  for (int i = 0; i < (dim_len - 1); ++i) {
    rep_times = 1;
    mode_i = 0;
    ub_rep_times = GetCeilInt(dst_size_vec[i], avail_ub_size_align);
    ub_rep_times = std::max(ub_rep_times, GetCeilInt(dst_size_vec[i], MAX_NBURST));
    if (CheckStride(byte_per_data, dst_size_vec[dim_len - 1],
                    dst_stride_vec[i]) && (data_each_block != 0)) {
      if (dst_stride_vec[i] % data_each_block != 0) {
        mode_i += 1;
      }
      mode_i += 1;
      rep_times = GetDiv(dst_size_vec[i], ub_rep_times);
    }
    if (CheckStride(byte_per_data, dst_size_vec[dim_len - 1],
                    src_stride_vec[i]) && (data_each_block != 0)) {
      if (src_stride_vec[i] % data_each_block != 0) {
        mode_i += DIM_THREE;
      }     
      rep_times *= GetDiv(dst_size_vec[i], ub_rep_times);
      mode_i += DIM_THREE;
    }
    rep_block = GetDiv(dst_size_vec[i], GetCeilInt(dst_size_vec[i], tiling_params->tiling_core_num));
    max_vector.insert(max_vector.end(), {rep_times, rep_block, mode_i});
  }
  return CalIndex(max_vector, dim_len - 1);
}

void CalRunningInfoViewCopyThreeDim(const optiling::ViewCopyCompileInfo* compile_info,
                                    optiling::ViewCopyTilingParams* tiling_params,
                                    const ge::DataType &dst_data_type,
                                    const std::vector<int64_t> &dst_size_vec,
                                    const std::vector<int64_t> &src_stride_vec,
                                    const std::vector<int64_t> &dst_stride_vec) {
  int64_t byte_per_data = GetBytePerData(dst_data_type);
  tiling_params->move_rep_time_dst_tail = compile_info->ub_size - UB_USED;
  std::vector<int64_t> max_vector;
  std::pair<int64_t, int64_t> index = CalRunningInfoViewCopySelectDim(tiling_params,
                                                                      dst_data_type, dst_size_vec,
                                                                      src_stride_vec, dst_stride_vec, max_vector);
  CalRunningCaseThreeDimsBatchDataMove(tiling_params, dst_size_vec,
                                       dst_stride_vec, src_stride_vec, byte_per_data,
                                       index.first, max_vector[index.first * DIM_THREE + DIM_TWO]);
}

namespace optiling {
static ge::graphStatus ViewCopyTiling(gert::TilingContext* context) {
  OP_LOGD(context->GetNodeName(), "ViewCopyTiling running begin.");
  // get compile info.
  const ViewCopyCompileInfo* compile_info = static_cast<const ViewCopyCompileInfo*>(context->GetCompileInfo());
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