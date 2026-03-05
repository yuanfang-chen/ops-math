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
 * \file reduce_sum_without_none.h
 * \brief L0 operator interface for reduce_sum_without_none
 */

#ifndef OP_API_REDUCE_SUM_WITHOUT_NONE_H
#define OP_API_REDUCE_SUM_WITHOUT_NONE_H

#include "aclnn/aclnn_base.h"

namespace l0op {

/**
 * @brief ReduceSumWithoutNone L0 算子接口
 * @param x 输入张量
 * @param axes 归约轴
 * @param keepDims 是否保持维度
 * @param executor 执行器
 * @return 输出张量
 * 
 * @note 空 axes 时归约所有维度（对齐 torch.nansum 行为）
 */
const aclTensor* ReduceSumWithoutNone(
    const aclTensor* x,
    const aclIntArray* axes,
    bool keepDims,
    aclOpExecutor* executor);

}  // namespace l0op

#endif  // OP_API_REDUCE_SUM_WITHOUT_NONE_H
