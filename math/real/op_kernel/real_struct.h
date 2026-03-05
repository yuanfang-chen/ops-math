/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file real_struct.h
 * \brief
 */

#ifndef REAL_STRUCT_H
#define REAL_STRUCT_H

#include "atvoss/elewise/elewise_base_struct.h"

using namespace Ops::Base;

namespace RealNs {

struct RealTilingData {
    EleBaseTilingData baseTiling;
};

}
#endif // REAL_STRUCT_H
