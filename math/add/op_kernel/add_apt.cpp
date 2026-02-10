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
 * \file add_apt.cpp
 * \brief add kernel
 */

#include "kernel_operator.h"
#include "arch35/add_dag.h"
#include "arch35/add_struct.h"
#include "atvoss/broadcast/broadcast_sch.h"
#include <iostream>

using namespace Ops::Base;
using namespace AscendC;
using namespace std;

template <uint64_t schMode>
__global__ __aicore__ void add(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    constexpr bool isMixDtype = (std::is_same<DTYPE_X1, half>::value && std::is_same<DTYPE_X2, float>::value) ||
                                (std::is_same<DTYPE_X1, float>::value && std::is_same<DTYPE_X2, half>::value) ||
                                (std::is_same<DTYPE_X1, bfloat16_t>::value && std::is_same<DTYPE_X2, float>::value) ||
                                (std::is_same<DTYPE_X1, float>::value && std::is_same<DTYPE_X2, bfloat16_t>::value);
    constexpr bool isNeedCast = (std::is_same<DTYPE_X1, half>::value || std::is_same<DTYPE_X1, bfloat16_t>::value ||
                                 std::is_same<DTYPE_X1, float>::value) &&
                                (!isMixDtype);

    std::cout << "C00949514_add" << std::endl;
    if constexpr (std::is_same<DTYPE_X1, bool>::value) {
        std::cout << "C00949514_bool" << std::endl;
        using OpDag = AddOp::AddBoolCompute<int8_t>::OpDag;
        BroadcastSch<schMode, OpDag> sch(tiling);
        sch.Process(x1, x2, y);
    } else if constexpr (isMixDtype) {
        std::cout << "C00949514_isMixDtype" << std::endl;
        using OpDag = AddOp::AddMixDtypeCompute<DTYPE_X1, DTYPE_X2>::OpDag;
        BroadcastSch<schMode, OpDag> sch(tiling);
        sch.Process(x1, x2, y);
    } else if constexpr (isNeedCast) {
        std::cout << "C00949514_isNeedCast" << std::endl;
        using OpDag = AddOp::AddWithCastCompute<DTYPE_X1>::OpDag;
        BroadcastSch<schMode, OpDag> sch(tiling);
        sch.Process(x1, x2, y);
    } else {
        std::cout << "C00949514_noNeedCast" << std::endl;
        using OpDag = AddOp::AddWithoutCastCompute<DTYPE_X1>::OpDag;
        BroadcastSch<schMode, OpDag> sch(tiling);
        sch.Process(x1, x2, y);
    }
}
