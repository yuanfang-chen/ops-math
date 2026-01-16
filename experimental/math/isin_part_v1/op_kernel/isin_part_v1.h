/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2025 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Liu Jun <@kbryantttt>
 * - Su Tonghua <@sutonghua>
 *
 * This program is free software: you can redistribute it and/or modify it.
 * Licensed under the CANN Open Software License Agreement Version 2.0 (the "License").
 * You may not use this file except in compliance with the License.
 * See the LICENSE file at the root of the repository for the full text of the License.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTIES OF ANY KIND, EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*!
 * \file isin_part_v1.h
 * \brief
 */
#ifndef __ISIN_PART_V1_H__
#define __ISIN_PART_V1_H__

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "isin_part_v1_tiling_data.h"
#include "isin_part_v1_tiling_key.h"
namespace NsIsinPartV1 {

using namespace AscendC;
constexpr int32_t BUFFER_NUM = 2;
template <typename T>
class IsinPartV1 {
public:
  __aicore__ inline IsinPartV1(){};
  __aicore__ inline void Init(GM_ADDR value, GM_ADDR index, GM_ADDR z, const IsinPartV1TilingData* tilingData);
  __aicore__ inline void Process();
  __aicore__ inline void GMout(int32_t start, int32_t end);
  __aicore__ inline void Compute();

private:
  __gm__ T * valueGm;
  __gm__ int32_t * indexGm;
  __gm__ bool * zGm;
  uint32_t coreDataNum;
  uint32_t tileNum;
  int64_t elementsNum;
  int64_t totalLength;
  uint32_t blockStart;
  uint32_t blockEnd;
  uint32_t blockLength;
  uint32_t tileLength;
};

template <typename T>
__aicore__ inline void IsinPartV1<T>::Init(GM_ADDR value, GM_ADDR index, GM_ADDR z, const IsinPartV1TilingData* tilingData)
{
  ASSERT(AscendC::GetBlockNum() != 0 && "block dim can not be zero!");
  uint32_t coreNum = AscendC::GetBlockIdx();
  uint32_t globalBufferIndex = tilingData->bigCoreDataNum * AscendC::GetBlockIdx();
  this->elementsNum = tilingData->elementsNum;
  this->totalLength = tilingData->totalLength;
  this->blockLength = totalLength / AscendC::GetBlockNum();
  this->blockStart = this->blockLength * AscendC::GetBlockIdx();
  this->blockEnd = (AscendC::GetBlockIdx() != AscendC::GetBlockNum() - 1)
                  ? this->blockLength * (AscendC::GetBlockIdx() + 1)
                  : totalLength;
  
  this->valueGm = (__gm__ T *)value;
  this->indexGm = (__gm__ int32_t *)index;
  this->zGm = (__gm__ bool *)z;
  
  // modify blockStart
  if(this->blockStart){
      T startValue = this->valueGm[this->blockStart-1];
      while(startValue == this->valueGm[this->blockStart] && this->blockStart != this->blockEnd)
          this->blockStart++;
  }
  
  // modify blockEnd
  if(this->blockEnd != totalLength && this->blockStart != this->blockEnd){
      T endValue = this->valueGm[this->blockEnd-1];
      while(endValue == this->valueGm[this->blockEnd]) this->blockEnd++;
  }
  
  this->blockLength = this->blockEnd - this->blockStart;
}

template <typename T>
__aicore__ inline void IsinPartV1<T>::GMout(int32_t start, int32_t end)
{
    for(int i = start; i <= end; i++){
        this->zGm[this->indexGm[i]] = true;
    }
}

template <typename T>
__aicore__ inline void IsinPartV1<T>::Compute()
{
  int32_t pre = this->blockStart;
  int32_t gmOutTriggered = 0;
  for (int j = this->blockStart; j < this->blockEnd; ++j) {
      if (this->indexGm[j] >= this->elementsNum 
          && this->indexGm[pre] < this->elementsNum
          && gmOutTriggered == 0 
          && this->valueGm[j] == this->valueGm[pre]
      ) {
          GMout(pre, j-1);
          gmOutTriggered = 1;
      }
      else if (j > pre && this->valueGm[j] != this->valueGm[pre]) {
          gmOutTriggered = 0;
          pre = j;
      }
  }
}

template <typename T>
__aicore__ inline void IsinPartV1<T>::Process()
{
  if(this->blockStart != this->blockEnd)
    Compute();
}

} // namespace NsIsinPartV1
#endif // Isin_Part_V1_H