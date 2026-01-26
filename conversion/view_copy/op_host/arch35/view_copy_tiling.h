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
 * \file view_copy_tiling.h
 * \brief
 */
#ifndef OPS_BUILT_IN_OP_TILING_RUNTIME_VIEW_COPY_H
#define OPS_BUILT_IN_OP_TILING_RUNTIME_VIEW_COPY_H
#include "register/op_impl_registry.h"

namespace optiling {
struct ViewCopyCompileInfo {
  int64_t full_core_num;
  int64_t ub_size;
  bool isAscendc;
  int64_t CoreNum;
  int64_t ubSize;
};

struct ViewCopyTilingParams {
  int64_t tiling_mode = 0;
  int64_t move_per_task = 0;
  int64_t total_per_task = 0;
  int64_t dst_offset = 0;
  int64_t data_align = 0;
  int64_t task_num = 0;
  int64_t batch_num = 0;
  int64_t batch_size = 0;
  int64_t src_move_size = 0;
  int64_t dst_move_size = 0;
  int64_t tail_align = 0;
  int64_t tail_move_num = 0;
  int64_t move_rep_time_src = 0;
  int64_t move_rep_time_src_tail = 0;
  int64_t move_rep_time_dst = 0;
  int64_t move_rep_time_dst_tail = 0;
  int64_t move_burst = 0;
  int64_t move_stride = 0;
  int64_t left_num = 0;
  int64_t ub_offset = 0;
  int64_t ub_offset_tail = 0;
  int64_t once_move_in = 0;
  int64_t once_move_out = 0;
  int64_t rep_move_burst = 0;
  int64_t rep_times = 0;
  int64_t dst_move_size_rep = 0;
  int64_t src_move_size_rep = 0; 
  int64_t move_stride_src = 0;
  int64_t move_stride_dst = 0;
  int64_t move_stride_tail_src = 0;
  int64_t move_stride_tail_dst = 0;
  int64_t offset_src = 0;
  int64_t offset_dst = 0;
  int64_t tiling_core_num = 1;
  int64_t dim_four = 0;
  int64_t dim_four_src_stride = 0;
  int64_t dim_four_dst_stride = 0;
  int64_t dim_three = 0;
  int64_t dim_three_src_stride = 0;
  int64_t dim_three_dst_stride = 0;
};
}  // namespace optiling
#endif  // OPS_BUILT_IN_OP_TILING_RUNTIME_VIEW_COPY_H