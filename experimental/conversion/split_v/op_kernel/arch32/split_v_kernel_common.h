#pragma once

#include "kernel_operator.h"
#include "kernel_operator_list_tensor_intf.h"
#include "../split_v_tiling_data.h"
using namespace AscendC;

namespace split_v_kernel {
constexpr uint32_t kBufferNum = 2;
constexpr uint32_t kBlockSize = 32;
constexpr uint32_t kTransSize = 16 * 16;

template <typename T>
__aicore__ inline uint32_t GetAlignNum()
{
    return kBlockSize / sizeof(T);
}

__aicore__ inline uint32_t AlignUp(uint32_t value, uint32_t align)
{
    return (value + align - 1) / align * align;
}

__aicore__ inline uint64_t AlignUp(uint64_t value, uint64_t align)
{
    return (value + align - 1) / align * align;
}

template <typename T>
__aicore__ inline void InitTailPadParams(uint64_t length, uint64_t alignedLength, DataCopyParams& copyParams,
                                         DataCopyPadParams& padParams)
{
    copyParams = {1, 0, 0, 0};
    copyParams.blockLen = length * sizeof(T);
    padParams = {1, 0, 0, 0};
    padParams.rightPadding = alignedLength - length;
}

template <typename T>
__aicore__ inline void InitTailCopyOutParams(uint64_t length, DataCopyParams& copyParams)
{
    copyParams = {1, 0, 0, 0};
    copyParams.blockLen = length * sizeof(T);
}
}  // namespace split_v_kernel

