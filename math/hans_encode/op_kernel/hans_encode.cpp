/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file hans_encode.cpp
 * \brief
 */
#include "hans_const.h"
#include "hans_pdf_statistic_base.h"
#include "hans_encode_base.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void hans_encode(GM_ADDR input, GM_ADDR pdf, GM_ADDR pdf_ref, GM_ADDR mantissa, GM_ADDR fixed, GM_ADDR var, GM_ADDR workspace, GM_ADDR tiling) 
{
  GET_TILING_DATA(tilingData, tiling);
  SetSysWorkspace(workspace);
  HansEncodeNS::HansEncodeInitConfig config = {input, pdf, mantissa, fixed, var, workspace, &tilingData};
#if ORIG_DTYPE_INPUT_TENSOR != DT_FLOAT
  if (TILING_KEY_IS(2)) {
#ifdef __DAV_C220_VEC__
    TPipe pipe;
    if (tilingData.statistic) {
      HansEncodeNS::AnsPdfStatistic<half> op;
      op.Init(&pipe, config);
      op.Process();
    }
    HansEncodeNS::HansEncode<half> opEncode;
    opEncode.Init(&pipe, config);
    opEncode.Process();
#endif
  }
#else
  if (TILING_KEY_IS(4)) {
#ifdef __DAV_C220_VEC__
    TPipe pipe;
    if (tilingData.statistic) {
      HansEncodeNS::AnsPdfStatistic<float> op;
      op.Init(&pipe, config);
      op.Process();
    }
    HansEncodeNS::HansEncode<float> opEncode;
    opEncode.Init(&pipe, config);
    opEncode.Process();
#endif
  }
#endif
}
