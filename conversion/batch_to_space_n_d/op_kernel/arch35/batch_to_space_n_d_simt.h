/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef _BATCH_TO_SPACE_N_D_SIMT_H_
#define _BATCH_TO_SPACE_N_D_SIMT_H_

#include "kernel_operator.h"
#include "batch_to_space_n_d_tiling_data.h"

namespace B2SND {
using namespace AscendC;
#ifdef __DAV_FPGA__
constexpr uint32_t THREAD_NUM_LAUNCH_BOUND = 512;
constexpr uint32_t HALF_THREAD_NUM_LAUNCH_BOUND = 256;
#else
constexpr uint32_t THREAD_NUM_LAUNCH_BOUND = 2048;
constexpr uint32_t HALF_THREAD_NUM_LAUNCH_BOUND = 1024;
#endif
template <typename T, typename U>
class BatchToSpaceNDSIMT {
public:
    __aicore__ inline BatchToSpaceNDSIMT(){};
    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR block_shape, GM_ADDR crops, GM_ADDR y, const B2SNDSimtTilingData* tilingData);
    __aicore__ inline void Process(GM_ADDR tiling);

private:
    GlobalTensor<T> xGm_;
    GlobalTensor<T> yGm_;
};

template <typename T, typename U>
__aicore__ inline void Init(
    GM_ADDR x, GM_ADDR block_shape, GM_ADDR crops, GM_ADDR y, const B2SNDSimtTilingData* tilingData)
{}

template <typename T, typename U>
__aicore__ inline void Process(GM_ADDR tiling)
{}

} // namespace B2SND

#endif // _BATCH_TO_SPACE_N_D_SIMT_H_
