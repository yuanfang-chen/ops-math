/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file reduce_log_sum_exp.cpp
 * \brief kernel implementation for reduce_log_sum_exp
 */

#include "kernel_operator.h"

#if __has_include("reduce_log_sum_exp_tiling.h")
#include "reduce_log_sum_exp_tiling.h"
#else
#include <cstdint>

namespace optiling {
constexpr uint32_t kReduceLogSumExpModeAllReduce = 1U;
constexpr uint32_t kReduceLogSumExpModeConsecutive = 2U;
constexpr uint32_t kReduceLogSumExpModeGeneric = 3U;

constexpr uint32_t kReduceLogSumExpDtypeFp16 = 0U;
constexpr uint32_t kReduceLogSumExpDtypeFp32 = 1U;
constexpr uint32_t kReduceLogSumExpDtypeBf16 = 2U;

constexpr uint32_t kReduceLogSumExpMaxRank = 16U;

struct ReduceLogSumExpTilingData {
  uint32_t mode_key;
  uint32_t dtype_code;
  uint32_t keep_dims;
  uint32_t rank;
  uint32_t block_dim;
  uint32_t reserved0;
  uint64_t reduced_mask;
  uint64_t total_numel;
  uint64_t output_count;
  uint64_t reduce_count;
  uint64_t outer_size;
  uint64_t inner_size;
  uint64_t input_dims[kReduceLogSumExpMaxRank];
  uint64_t input_strides[kReduceLogSumExpMaxRank];
};
}  // namespace optiling
#endif

#include <cstdint>
#include <type_traits>

namespace {

constexpr uint32_t kAlignBytes = 32U;
constexpr uint32_t kScalarBufElems = 8U;
constexpr uint32_t kTargetInputTileBytes = 16384U;
constexpr uint32_t kMinTileElems = 128U;
constexpr uint32_t kFp32ElemsPerRepeat = 64U;
constexpr uint32_t kWorkspaceFloatStrideElems = kAlignBytes / sizeof(float);

__aicore__ inline uint32_t AlignUpU32(uint32_t value, uint32_t align)
{
  if (align == 0U) {
    return value;
  }
  return (value + align - 1U) / align * align;
}

__aicore__ inline uint32_t CeilDivU32(uint32_t value, uint32_t divisor)
{
  if (divisor == 0U) {
    return 0U;
  }
  return (value + divisor - 1U) / divisor;
}

__aicore__ inline uint64_t CeilDivU64(uint64_t value, uint64_t divisor)
{
  if (divisor == 0U) {
    return 0U;
  }
  return (value + divisor - 1U) / divisor;
}

__aicore__ inline uint64_t AlignUpU64(uint64_t value, uint64_t align)
{
  if (align == 0U) {
    return value;
  }
  return (value + align - 1U) / align * align;
}

__aicore__ inline uint64_t MinU64(uint64_t lhs, uint64_t rhs)
{
  return (lhs < rhs) ? lhs : rhs;
}

__aicore__ inline float NegInfinity()
{
  return -1.0f / 0.0f;
}

struct LogicalBlockInfo {
  uint32_t block_idx;
  uint32_t block_num;
  bool active;
};

__aicore__ inline LogicalBlockInfo GetLogicalBlockInfo(uint32_t host_block_dim)
{
  const uint32_t host_blocks = (host_block_dim == 0U) ? 1U : host_block_dim;
  uint32_t raw_block_num = static_cast<uint32_t>(AscendC::GetBlockNum());
  if (raw_block_num == 0U) {
    raw_block_num = 1U;
  }
  const uint32_t raw_block_idx = static_cast<uint32_t>(AscendC::GetBlockIdx());

  uint32_t sub_num = static_cast<uint32_t>(AscendC::GetSubBlockNum());
  if (sub_num == 0U) {
    sub_num = 1U;
  }
  const uint32_t sub_idx = static_cast<uint32_t>(AscendC::GetSubBlockIdx());

  uint32_t deduced_sub_num = sub_num;
  uint32_t deduced_sub_idx = sub_idx;
  if (deduced_sub_num == 1U && raw_block_num > host_blocks && (raw_block_num % host_blocks) == 0U) {
    deduced_sub_num = raw_block_num / host_blocks;
    deduced_sub_idx = raw_block_idx % deduced_sub_num;
  }

  LogicalBlockInfo info = {0U, host_blocks, false};
  // 不同运行时下 block 编码可能不同，这里统一折叠到 host 侧声明的物理 block 维度。
  if (deduced_sub_num > 1U && deduced_sub_idx != 0U) {
    info = {0U, host_blocks, false};
  } else if (deduced_sub_num == 1U && raw_block_num > host_blocks) {
    // 有些运行时会返回整片物理 AIV 数，而不是 host 侧声明的 task block 数。
    // 这时必须把超出的 block 显式关掉，否则会按更大的 block_num 分摊任务并访问越界 workspace。
    info = {raw_block_idx, host_blocks, raw_block_idx < host_blocks};
  } else if (raw_block_num < host_blocks) {
    info = {raw_block_idx, raw_block_num, raw_block_idx < raw_block_num};
  } else {
    uint32_t phys_block_idx = raw_block_idx;
    if (deduced_sub_num > 1U) {
      if (raw_block_num == host_blocks) {
        if (raw_block_idx >= host_blocks) {
          phys_block_idx = raw_block_idx / deduced_sub_num;
        }
      } else if ((raw_block_num % deduced_sub_num) == 0U && (raw_block_num / deduced_sub_num) == host_blocks) {
        phys_block_idx = raw_block_idx / deduced_sub_num;
      } else {
        info = {raw_block_idx, raw_block_num, raw_block_idx < raw_block_num};
      }
    } else if (raw_block_num != host_blocks) {
      info = {raw_block_idx, raw_block_num, raw_block_idx < raw_block_num};
    }

    if (!info.active && info.block_num == host_blocks) {
      info = {phys_block_idx, host_blocks, phys_block_idx < host_blocks};
    } else if (info.block_num == host_blocks && info.active) {
      info.block_idx = phys_block_idx;
      info.active = phys_block_idx < host_blocks;
    }
  }

  return info;
}

#ifdef REDUCE_LOG_SUM_EXP_KERNEL_RAW_TILING
__aicore__ inline void LoadRawTiling(optiling::ReduceLogSumExpTilingData &dst, GM_ADDR tiling)
{
  const __gm__ uint32_t *src = reinterpret_cast<const __gm__ uint32_t *>(tiling);
  uint32_t *dst_words = reinterpret_cast<uint32_t *>(&dst);
  constexpr uint32_t kWordCount = sizeof(optiling::ReduceLogSumExpTilingData) / sizeof(uint32_t);
  for (uint32_t i = 0; i < kWordCount; ++i) {
    dst_words[i] = src[i];
  }
}
#endif

__aicore__ inline int32_t FloorToInt(float value)
{
  const int32_t trunc_value = static_cast<int32_t>(value);
  return (static_cast<float>(trunc_value) > value) ? (trunc_value - 1) : trunc_value;
}

__aicore__ inline float FastExp(float value)
{
  constexpr float kLn2 = 0.6931471805599453f;
  constexpr float kInvLn2 = 1.4426950408889634f;

  if (value < -87.0f) {
    return 0.0f;
  }
  if (value > 88.0f) {
    value = 88.0f;
  }

  const int32_t exponent = FloorToInt(value * kInvLn2);
  const float remainder = value - static_cast<float>(exponent) * kLn2;
  const float remainder2 = remainder * remainder;
  const float remainder3 = remainder2 * remainder;
  const float remainder4 = remainder3 * remainder;
  const float remainder5 = remainder4 * remainder;
  const float remainder6 = remainder5 * remainder;
  const float poly = 1.0f + remainder + remainder2 * 0.5f + remainder3 * (1.0f / 6.0f) +
      remainder4 * (1.0f / 24.0f) + remainder5 * (1.0f / 120.0f) + remainder6 * (1.0f / 720.0f);

  union FloatBits {
    uint32_t u32;
    float fp32;
  };

  const int32_t scale_exponent = exponent + 127;
  if (scale_exponent <= 0) {
    return 0.0f;
  }
  if (scale_exponent >= 255) {
    return poly * 3.402823466e+38f;
  }

  FloatBits scale_bits;
  scale_bits.u32 = static_cast<uint32_t>(scale_exponent) << 23;
  return poly * scale_bits.fp32;
}

__aicore__ inline float FastLn(float value)
{
  constexpr float kLn2 = 0.6931471805599453f;
  if (value <= 0.0f) {
    return NegInfinity();
  }

  union FloatBits {
    uint32_t u32;
    float fp32;
  };

  FloatBits bits;
  bits.fp32 = value;
  const int32_t exponent = static_cast<int32_t>((bits.u32 >> 23) & 0xFFU) - 127;
  bits.u32 = (bits.u32 & 0x7FFFFFU) | (127U << 23);
  const float mantissa = bits.fp32;

  const float t = (mantissa - 1.0f) / (mantissa + 1.0f);
  const float t2 = t * t;
  float term = t;
  float series = term;
  term *= t2;
  series += term * (1.0f / 3.0f);
  term *= t2;
  series += term * (1.0f / 5.0f);
  term *= t2;
  series += term * (1.0f / 7.0f);
  term *= t2;
  series += term * (1.0f / 9.0f);
  term *= t2;
  series += term * (1.0f / 11.0f);
  return 2.0f * series + static_cast<float>(exponent) * kLn2;
}

template <typename T>
__aicore__ inline float ToFloat(T value)
{
  return static_cast<float>(value);
}

template <>
__aicore__ inline float ToFloat<bfloat16_t>(bfloat16_t value)
{
  union Bf16Bits {
    uint16_t u16;
    bfloat16_t bf16;
  };
  union Fp32Bits {
    uint32_t u32;
    float fp32;
  };

  Bf16Bits in_bits;
  Fp32Bits out_bits;
  in_bits.bf16 = value;
  out_bits.u32 = static_cast<uint32_t>(in_bits.u16) << 16;
  return out_bits.fp32;
}

template <typename T>
__aicore__ inline T FromFloat(float value)
{
  return static_cast<T>(value);
}

template <>
__aicore__ inline bfloat16_t FromFloat<bfloat16_t>(float value)
{
  union Bf16Bits {
    uint16_t u16;
    bfloat16_t bf16;
  };
  union Fp32Bits {
    uint32_t u32;
    float fp32;
  };

  Fp32Bits in_bits;
  Bf16Bits out_bits;
  in_bits.fp32 = value;
  const uint32_t bits = in_bits.u32;
  const uint32_t rounding_bias = 0x7FFFU + ((bits >> 16) & 1U);
  out_bits.u16 = static_cast<uint16_t>((bits + rounding_bias) >> 16);
  return out_bits.bf16;
}

template <>
__aicore__ inline float FromFloat<float>(float value)
{
  return value;
}

__aicore__ inline void UpdateStableLogSumExp(float value, float &current_max, float &current_sum)
{
  if (current_sum == 0.0f) {
    current_max = value;
    current_sum = 1.0f;
    return;
  }
  if (value <= current_max) {
    current_sum += FastExp(value - current_max);
    return;
  }
  current_sum = current_sum * FastExp(current_max - value) + 1.0f;
  current_max = value;
}

__aicore__ inline void CombineStablePartials(float partial_max, float partial_sum, float &current_max, float &current_sum)
{
  if (current_max != current_max) {
    return;
  }
  if (partial_max != partial_max) {
    current_max = partial_max;
    current_sum = 1.0f;
    return;
  }
  if (partial_sum == 0.0f) {
    return;
  }
  if (current_sum == 0.0f) {
    current_max = partial_max;
    current_sum = partial_sum;
    return;
  }
  if (partial_max <= current_max) {
    current_sum += partial_sum * FastExp(partial_max - current_max);
    return;
  }
  current_sum = current_sum * FastExp(current_max - partial_max) + partial_sum;
  current_max = partial_max;
}

template <typename T>
__aicore__ inline T FinalizeStableLogSumExp(float current_max, float current_sum)
{
  if (current_sum == 0.0f) {
    return FromFloat<T>(NegInfinity());
  }
  return FromFloat<T>(current_max + FastLn(current_sum));
}

__aicore__ inline uint64_t DecodeBaseOffset(uint64_t output_linear,
                                            const optiling::ReduceLogSumExpTilingData *tiling_data)
{
  uint64_t offset = 0U;
  for (int32_t axis = static_cast<int32_t>(tiling_data->rank) - 1; axis >= 0; --axis) {
    if ((tiling_data->reduced_mask & (1ULL << static_cast<uint64_t>(axis))) != 0U) {
      continue;
    }
    const uint64_t dim = tiling_data->input_dims[static_cast<uint32_t>(axis)];
    const uint64_t coord = (dim == 0U) ? 0U : (output_linear % dim);
    if (dim != 0U) {
      output_linear /= dim;
    }
    offset += coord * tiling_data->input_strides[static_cast<uint32_t>(axis)];
  }
  return offset;
}

template <typename T>
__aicore__ inline void ReduceGenericAt(const AscendC::GlobalTensor<T> &x_gm, AscendC::GlobalTensor<T> &y_gm,
                                       uint64_t output_linear, const optiling::ReduceLogSumExpTilingData *tiling_data)
{
  if (tiling_data->reduce_count == 0U) {
    y_gm.SetValue(output_linear, FromFloat<T>(NegInfinity()));
    return;
  }

  const uint64_t base_offset = DecodeBaseOffset(output_linear, tiling_data);
  float current_max = NegInfinity();
  float current_sum = 0.0f;
  for (uint64_t reduce_linear = 0U; reduce_linear < tiling_data->reduce_count; ++reduce_linear) {
    uint64_t tmp = reduce_linear;
    uint64_t input_offset = base_offset;
    for (int32_t axis = static_cast<int32_t>(tiling_data->rank) - 1; axis >= 0; --axis) {
      if ((tiling_data->reduced_mask & (1ULL << static_cast<uint64_t>(axis))) == 0U) {
        continue;
      }
      const uint64_t dim = tiling_data->input_dims[static_cast<uint32_t>(axis)];
      const uint64_t coord = (dim == 0U) ? 0U : (tmp % dim);
      if (dim != 0U) {
        tmp /= dim;
      }
      input_offset += coord * tiling_data->input_strides[static_cast<uint32_t>(axis)];
    }
    UpdateStableLogSumExp(ToFloat(x_gm.GetValue(input_offset)), current_max, current_sum);
  }
  y_gm.SetValue(output_linear, FinalizeStableLogSumExp<T>(current_max, current_sum));
}

template <typename T>
class FastReduceLogSumExpKernel {
public:
  __aicore__ inline FastReduceLogSumExpKernel() = default;

  __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR workspace,
                              const optiling::ReduceLogSumExpTilingData *tiling_data)
  {
    tiling_data_ = tiling_data;
    const LogicalBlockInfo logical_block = GetLogicalBlockInfo(tiling_data_->block_dim);
    block_idx_ = logical_block.block_idx;
    launch_block_num_ = (logical_block.block_num == 0U) ? 1U : logical_block.block_num;
    block_active_ = logical_block.active;
    outputs_per_core_ = CeilDivU64(tiling_data_->output_count, static_cast<uint64_t>(launch_block_num_));

    x_gm_.SetGlobalBuffer((__gm__ T *)x, tiling_data_->total_numel == 0U ? 1U : tiling_data_->total_numel);
    y_gm_.SetGlobalBuffer((__gm__ T *)y, tiling_data_->output_count == 0U ? 1U : tiling_data_->output_count);

    const bool is_allreduce = tiling_data_->mode_key == optiling::kReduceLogSumExpModeAllReduce;
    const bool is_last_axis =
        tiling_data_->mode_key == optiling::kReduceLogSumExpModeConsecutive && tiling_data_->inner_size == 1U;
    const bool is_inner_axis =
        tiling_data_->mode_key == optiling::kReduceLogSumExpModeConsecutive && tiling_data_->inner_size > 1U;
    const bool is_generic = tiling_data_->mode_key == optiling::kReduceLogSumExpModeGeneric;

    uint32_t align_elems = kAlignBytes / sizeof(T);
    tile_elems_ = kTargetInputTileBytes / sizeof(T);
    if (tile_elems_ < kMinTileElems) {
      tile_elems_ = kMinTileElems;
    }
    tile_elems_ = (tile_elems_ / align_elems) * align_elems;
    if (tile_elems_ < align_elems) {
      tile_elems_ = align_elems;
    }
    if (is_inner_axis && tiling_data_->inner_size > 0U) {
      uint64_t inner_tile_limit = MinU64(tiling_data_->inner_size, static_cast<uint64_t>(tile_elems_));
      uint32_t tuned_tile_elems = AlignUpU32(static_cast<uint32_t>(inner_tile_limit), align_elems);
      if (tuned_tile_elems < kMinTileElems) {
        tuned_tile_elems = kMinTileElems;
      }
      if (tuned_tile_elems < align_elems) {
        tuned_tile_elems = align_elems;
      }
      if (tuned_tile_elems < tile_elems_) {
        tile_elems_ = tuned_tile_elems;
      }
    }

    work_elems_ =
        AlignUpU32(CeilDivU32(tile_elems_, kFp32ElemsPerRepeat) * 2U, kAlignBytes / sizeof(float));
    if (work_elems_ < kScalarBufElems) {
      work_elems_ = kScalarBufElems;
    }

    if (is_allreduce || is_last_axis || is_inner_axis || is_generic) {
      pipe_.InitBuffer(in_buf_, tile_elems_ * sizeof(T));
    }
    if (is_allreduce || is_last_axis || is_generic) {
      pipe_.InitBuffer(float_buf_, tile_elems_ * sizeof(float));
      pipe_.InitBuffer(work_buf_, work_elems_ * sizeof(float));
    }
    if (is_last_axis || is_inner_axis) {
      if (is_inner_axis) {
        pipe_.InitBuffer(max_buf_, tile_elems_ * sizeof(float));
      }
      pipe_.InitBuffer(sum_buf_, tile_elems_ * sizeof(float));
      pipe_.InitBuffer(tmp_buf_, tile_elems_ * sizeof(float));
      pipe_.InitBuffer(out_buf_, tile_elems_ * sizeof(T));
    } else if (is_allreduce) {
      pipe_.InitBuffer(out_buf_, kScalarBufElems * sizeof(float));
      if (launch_block_num_ > 1U) {
        pipe_.InitBuffer(sync_buf_,
                         (static_cast<uint64_t>(launch_block_num_) * kWorkspaceFloatStrideElems + kScalarBufElems) *
                             sizeof(int32_t));
      }
    }
    if (is_allreduce || is_last_axis || is_generic) {
      pipe_.InitBuffer(scalar_buf_, kScalarBufElems * sizeof(float));
    }

    use_output_linear_partition_ = false;
    if (is_inner_axis && launch_block_num_ > 1U) {
      outputs_per_core_ = AlignUpU64(outputs_per_core_, static_cast<uint64_t>(align_elems));
      use_output_linear_partition_ = true;
    }
    output_begin_ = outputs_per_core_ * static_cast<uint64_t>(block_idx_);
    output_end_ = MinU64(tiling_data_->output_count, output_begin_ + outputs_per_core_);

    use_output_staging_ = false;
    stage_chunk_elems_ = AlignUpU64(outputs_per_core_, static_cast<uint64_t>(align_elems));
    if (tiling_data_->mode_key == optiling::kReduceLogSumExpModeAllReduce && launch_block_num_ > 1U &&
        workspace != nullptr) {
      const uint64_t sync_workspace_elems = static_cast<uint64_t>(launch_block_num_) * kWorkspaceFloatStrideElems;
      sync_workspace_gm_.SetGlobalBuffer((__gm__ int32_t *)workspace, sync_workspace_elems);
      workspace_float_gm_.SetGlobalBuffer((__gm__ float *)((__gm__ uint8_t *)workspace + sync_workspace_elems * sizeof(int32_t)),
                                          kWorkspaceFloatStrideElems);
    }
  }

  __aicore__ inline void ProcessAllReduce()
  {
    if (!block_active_) {
      return;
    }
    const uint64_t total_numel = tiling_data_->total_numel;
    if (total_numel == 0U) {
      if (block_idx_ == 0U) {
        y_gm_.SetValue(0U, FromFloat<T>(NegInfinity()));
      }
      if (launch_block_num_ > 1U) {
        AscendC::SyncAll();
      }
      return;
    }

    float partial_max = NegInfinity();
    float partial_sum = 0.0f;
    if (launch_block_num_ == 1U) {
      if (block_idx_ != 0U) {
        return;
      }
      AccumulateStableContiguousRange(0U, total_numel, partial_max, partial_sum);
      y_gm_.SetValue(0U, FinalizeStableLogSumExp<T>(partial_max, partial_sum));
      return;
    }

    const uint64_t chunk = CeilDivU64(total_numel, static_cast<uint64_t>(launch_block_num_));
    const uint64_t begin = chunk * static_cast<uint64_t>(block_idx_);
    const uint64_t end = MinU64(total_numel, begin + chunk);
    if (begin < end) {
      AccumulateStableContiguousRange(begin, end - begin, partial_max, partial_sum);
    }
    AscendC::LocalTensor<int32_t> sync_local =
        sync_buf_.Get<int32_t>(static_cast<uint64_t>(launch_block_num_) * kWorkspaceFloatStrideElems + kScalarBufElems);
    AscendC::InitDetermineComputeWorkspace(sync_workspace_gm_, sync_local);
    AscendC::WaitPreBlock(sync_workspace_gm_, sync_local);

    if (block_idx_ == 0U) {
      StoreWorkspaceStablePair(0U, partial_max, partial_sum);
    } else {
      float global_max = NegInfinity();
      float global_sum = 0.0f;
      LoadWorkspaceStablePair(0U, global_max, global_sum);
      CombineStablePartials(partial_max, partial_sum, global_max, global_sum);
      StoreWorkspaceStablePair(0U, global_max, global_sum);
    }

    if (block_idx_ + 1U == launch_block_num_) {
      float final_max = NegInfinity();
      float final_sum = 0.0f;
      LoadWorkspaceStablePair(0U, final_max, final_sum);
      y_gm_.SetValue(0U, FinalizeStableLogSumExp<T>(final_max, final_sum));
    }
    AscendC::NotifyNextBlock(sync_workspace_gm_, sync_local);
  }

  __aicore__ inline void ProcessIdentityCopy()
  {
    if (!block_active_) {
      return;
    }
    uint32_t launch_block_num = launch_block_num_;
    if (launch_block_num == 0U) {
      launch_block_num = 1U;
    }
    uint64_t outputs_per_core =
        CeilDivU64(tiling_data_->output_count, static_cast<uint64_t>(launch_block_num));
    outputs_per_core = AlignUpU64(outputs_per_core, static_cast<uint64_t>(GetAlignElems()));
    const uint64_t begin = outputs_per_core * static_cast<uint64_t>(block_idx_);
    const uint64_t end = MinU64(tiling_data_->output_count, begin + outputs_per_core);
    if (begin >= end) {
      return;
    }

    uint64_t cur = begin;
    while (cur < end) {
      const uint32_t cur_elems = static_cast<uint32_t>(MinU64(end - cur, static_cast<uint64_t>(tile_elems_)));
      AscendC::LocalTensor<T> in_local = in_buf_.Get<T>(tile_elems_);
      LoadContiguousTileFrom(x_gm_, in_local, cur, cur_elems);
      const bool aligned_copy =
          ((cur % static_cast<uint64_t>(GetAlignElems())) == 0U) &&
          ((cur_elems % GetAlignElems()) == 0U);
      if (aligned_copy) {
        AscendC::DataCopy(y_gm_[cur], in_local, cur_elems);
        AscendC::PipeBarrier<PIPE_ALL>();
      } else {
        for (uint32_t idx = 0U; idx < cur_elems; ++idx) {
          y_gm_.SetValue(cur + static_cast<uint64_t>(idx), in_local.GetValue(idx));
        }
      }
      cur += static_cast<uint64_t>(cur_elems);
    }
  }

  __aicore__ inline void ProcessLastAxis()
  {
    if (!block_active_) {
      return;
    }
    const uint64_t row_elems = tiling_data_->reduce_count;
    uint32_t launch_block_num = launch_block_num_;
    if (launch_block_num == 0U) {
      launch_block_num = 1U;
    }
    const uint32_t block_idx = block_idx_;
    uint64_t outputs_per_core =
        CeilDivU64(tiling_data_->output_count, static_cast<uint64_t>(launch_block_num));
    outputs_per_core = AlignUpU64(outputs_per_core, static_cast<uint64_t>(GetAlignElems()));
    const uint64_t begin = outputs_per_core * static_cast<uint64_t>(block_idx);
    const uint64_t end = MinU64(tiling_data_->output_count, begin + outputs_per_core);

    uint64_t row_idx = begin;
    while (row_idx < end) {
      const uint32_t cur_rows = static_cast<uint32_t>(MinU64(end - row_idx, static_cast<uint64_t>(tile_elems_)));
      AscendC::LocalTensor<T> out_local = out_buf_.Get<T>(tile_elems_);
      for (uint32_t local_idx = 0U; local_idx < cur_rows; ++local_idx) {
        const uint64_t cur_row = row_idx + static_cast<uint64_t>(local_idx);
        if (row_elems == 0U) {
          out_local.SetValue(local_idx, FromFloat<T>(NegInfinity()));
          continue;
        }
        const uint64_t gm_offset = cur_row * row_elems;
        if (row_elems == 1U) {
          out_local.SetValue(local_idx, x_gm_.GetValue(gm_offset));
          continue;
        }
        float current_max = NegInfinity();
        float current_sum = 0.0f;
        AccumulateStableContiguousRange(gm_offset, row_elems, current_max, current_sum);
        out_local.SetValue(local_idx, FinalizeStableLogSumExp<T>(current_max, current_sum));
      }
      AscendC::PipeBarrier<PIPE_ALL>();

      const bool aligned_copy =
          ((row_idx % static_cast<uint64_t>(GetAlignElems())) == 0U) &&
          ((cur_rows % GetAlignElems()) == 0U);
      if (aligned_copy) {
        AscendC::DataCopy(y_gm_[row_idx], out_local, cur_rows);
        AscendC::PipeBarrier<PIPE_ALL>();
      } else {
        for (uint32_t local_idx = 0U; local_idx < cur_rows; ++local_idx) {
          y_gm_.SetValue(row_idx + static_cast<uint64_t>(local_idx), out_local.GetValue(local_idx));
        }
      }
      row_idx += static_cast<uint64_t>(cur_rows);
    }
  }

  __aicore__ inline void ProcessInnerAxis()
  {
    if (!block_active_) {
      return;
    }
    const uint64_t inner_size = tiling_data_->inner_size;
    const uint64_t row_stride = tiling_data_->reduce_count * inner_size;
    if (!use_output_staging_ && !use_output_linear_partition_) {
      const uint64_t rows_per_core =
          CeilDivU64(tiling_data_->outer_size, static_cast<uint64_t>(launch_block_num_));
      const uint64_t begin_row = rows_per_core * static_cast<uint64_t>(block_idx_);
      const uint64_t end_row = MinU64(tiling_data_->outer_size, begin_row + rows_per_core);
      for (uint64_t row_idx = begin_row; row_idx < end_row; ++row_idx) {
        const uint64_t row_base = row_idx * row_stride;
        const uint64_t out_base = row_idx * inner_size;
        uint64_t inner_offset = 0U;
        while (inner_offset < inner_size) {
          const uint32_t cur_elems = static_cast<uint32_t>(MinU64(inner_size - inner_offset, tile_elems_));
          ProcessInnerTile(row_base, static_cast<uint32_t>(inner_offset), cur_elems, out_base + inner_offset);
          inner_offset += static_cast<uint64_t>(cur_elems);
        }
      }
      return;
    }
    uint64_t output_linear = output_begin_;
    while (output_linear < output_end_) {
      const uint64_t row_idx = (inner_size == 0U) ? 0U : (output_linear / inner_size);
      const uint64_t inner_offset = (inner_size == 0U) ? 0U : (output_linear % inner_size);
      const uint64_t row_base = row_idx * row_stride;
      const uint32_t cur_elems = static_cast<uint32_t>(
          MinU64(MinU64(output_end_ - output_linear, inner_size - inner_offset), static_cast<uint64_t>(tile_elems_)));
      ProcessInnerTile(row_base, static_cast<uint32_t>(inner_offset), cur_elems, output_linear);
      output_linear += static_cast<uint64_t>(cur_elems);
    }
  }

  __aicore__ inline void ProcessGeneric()
  {
    if (!block_active_) {
      return;
    }
    uint32_t launch_block_num = launch_block_num_;
    if (launch_block_num == 0U) {
      launch_block_num = 1U;
    }
    const uint32_t block_idx = block_idx_;
    const uint64_t outputs_per_core =
        CeilDivU64(tiling_data_->output_count, static_cast<uint64_t>(launch_block_num));
    const uint64_t begin = outputs_per_core * static_cast<uint64_t>(block_idx);
    const uint64_t end = MinU64(tiling_data_->output_count, begin + outputs_per_core);

    if (TryProcessSingleKeepAxisGeneric(begin, end)) {
      return;
    }
    for (uint64_t output_linear = begin; output_linear < end; ++output_linear) {
      ReduceGenericAt(x_gm_, y_gm_, output_linear, tiling_data_);
    }
  }

  __aicore__ inline void FinalizeStagedOutput()
  {
    if (!use_output_staging_) {
      return;
    }
    AscendC::SyncAll();
    if (!block_active_) {
      return;
    }
    if (block_idx_ != 0U) {
      return;
    }

    for (uint32_t core_idx = 0U; core_idx < launch_block_num_; ++core_idx) {
      const uint64_t src_offset = static_cast<uint64_t>(core_idx) * stage_chunk_elems_;
      const uint64_t dst_offset = static_cast<uint64_t>(core_idx) * outputs_per_core_;
      if (dst_offset >= tiling_data_->output_count) {
        break;
      }
      const uint64_t valid_count = MinU64(outputs_per_core_, tiling_data_->output_count - dst_offset);
      for (uint64_t idx = 0U; idx < valid_count; ++idx) {
        y_gm_.SetValue(dst_offset + idx, workspace_out_gm_.GetValue(src_offset + idx));
      }
    }
  }

private:
  __aicore__ inline uint32_t GetAlignElems() const
  {
    return kAlignBytes / sizeof(T);
  }

  __aicore__ inline uint64_t DstOffset(uint64_t out_offset) const
  {
    return use_output_staging_ ? (out_offset - output_begin_) : out_offset;
  }

  __aicore__ inline void StoreOutputValue(uint64_t out_offset, T value)
  {
    const uint64_t dst_offset = DstOffset(out_offset);
    if (use_output_staging_) {
      workspace_local_out_gm_.SetValue(dst_offset, value);
    } else {
      y_gm_.SetValue(dst_offset, value);
    }
  }

  __aicore__ inline bool TryProcessSingleKeepAxisGeneric(uint64_t begin, uint64_t end)
  {
    int32_t keep_axis = -1;
    for (uint32_t axis = 0U; axis < tiling_data_->rank; ++axis) {
      if ((tiling_data_->reduced_mask & (1ULL << static_cast<uint64_t>(axis))) != 0U) {
        continue;
      }
      if (keep_axis >= 0) {
        return false;
      }
      keep_axis = static_cast<int32_t>(axis);
    }

    if (keep_axis < 0) {
      return false;
    }

    if (tiling_data_->reduce_count == 0U) {
      for (uint64_t output_linear = begin; output_linear < end; ++output_linear) {
        StoreOutputValue(output_linear, FromFloat<T>(NegInfinity()));
      }
      return true;
    }

    const uint64_t kept_dim = tiling_data_->input_dims[static_cast<uint32_t>(keep_axis)];
    if (kept_dim != tiling_data_->output_count) {
      return false;
    }

    const uint64_t segment_len = tiling_data_->input_strides[static_cast<uint32_t>(keep_axis)];
    if (segment_len == 0U) {
      return false;
    }

    const uint64_t packed_stride = kept_dim * segment_len;
    if (packed_stride == 0U || (tiling_data_->total_numel % packed_stride) != 0U) {
      return false;
    }
    const uint64_t prefix_count = tiling_data_->total_numel / packed_stride;

    for (uint64_t output_linear = begin; output_linear < end; ++output_linear) {
      float current_max = NegInfinity();
      float current_sum = 0.0f;
      const uint64_t axis_offset = output_linear * segment_len;
      for (uint64_t prefix_idx = 0U; prefix_idx < prefix_count; ++prefix_idx) {
        const uint64_t gm_offset = prefix_idx * packed_stride + axis_offset;
        AccumulateStableContiguousRange(gm_offset, segment_len, current_max, current_sum);
        if (current_max != current_max) {
          break;
        }
      }
      StoreOutputValue(output_linear, FinalizeStableLogSumExp<T>(current_max, current_sum));
    }
    return true;
  }

  __aicore__ inline void UpdateRangeMaxScalar(uint64_t gm_offset, uint64_t elem_count, float &row_max)
  {
    for (uint64_t idx = 0U; idx < elem_count; ++idx) {
      const float value = ToFloat(x_gm_.GetValue(gm_offset + idx));
      if (value > row_max || value != value) {
        row_max = value;
      }
    }
  }

  __aicore__ inline float AccumulateRangeExpSumScalar(uint64_t gm_offset, uint64_t elem_count)
  {
    float row_sum = 0.0f;
    for (uint64_t idx = 0U; idx < elem_count; ++idx) {
      row_sum += ApplyExpScalar(ToFloat(x_gm_.GetValue(gm_offset + idx)));
    }
    return row_sum;
  }

  __aicore__ inline void ProcessInnerTileScalar(uint64_t row_base, uint32_t inner_offset, uint32_t elem_count,
                                                uint64_t out_offset)
  {
    if (tiling_data_->reduce_count == 0U) {
      for (uint32_t idx = 0U; idx < elem_count; ++idx) {
        y_gm_.SetValue(out_offset + static_cast<uint64_t>(idx), FromFloat<T>(NegInfinity()));
      }
      return;
    }

    for (uint32_t inner_idx = 0U; inner_idx < elem_count; ++inner_idx) {
      float current_sum = 0.0f;
      const uint64_t base_offset = row_base + static_cast<uint64_t>(inner_offset) + static_cast<uint64_t>(inner_idx);
      for (uint64_t reduce_idx = 0U; reduce_idx < tiling_data_->reduce_count; ++reduce_idx) {
        const uint64_t input_offset = base_offset + reduce_idx * tiling_data_->inner_size;
        current_sum += ApplyExpScalar(ToFloat(x_gm_.GetValue(input_offset)));
      }
      StoreOutputValue(out_offset + static_cast<uint64_t>(inner_idx), FromFloat<T>(ApplyLnScalar(current_sum)));
    }
  }

  __aicore__ inline void StoreOutputTile(AscendC::LocalTensor<float> &src, uint64_t out_offset, uint32_t elem_count)
  {
    const uint64_t dst_offset = DstOffset(out_offset);
    const uint32_t align_elems = kAlignBytes / sizeof(T);
    const bool gm_aligned = (dst_offset % align_elems) == 0U;
    const uint32_t aligned_prefix = gm_aligned ? ((elem_count / align_elems) * align_elems) : 0U;
    if constexpr (std::is_same_v<T, float>) {
      if (use_output_staging_) {
        for (uint32_t idx = 0U; idx < elem_count; ++idx) {
          workspace_local_out_gm_.SetValue(dst_offset + static_cast<uint64_t>(idx), src.GetValue(idx));
        }
      } else {
        if (aligned_prefix != 0U) {
          AscendC::DataCopy(y_gm_[dst_offset], src, aligned_prefix);
          AscendC::PipeBarrier<PIPE_ALL>();
        }
        for (uint32_t idx = aligned_prefix; idx < elem_count; ++idx) {
          y_gm_.SetValue(dst_offset + static_cast<uint64_t>(idx), FromFloat<T>(src.GetValue(idx)));
        }
      }
      AscendC::PipeBarrier<PIPE_ALL>();
    } else {
      AscendC::LocalTensor<T> out_local = out_buf_.Get<T>(tile_elems_);
      AscendC::Cast(out_local, src, AscendC::RoundMode::CAST_NONE, elem_count);
      AscendC::PipeBarrier<PIPE_ALL>();
      if (use_output_staging_) {
        for (uint32_t idx = 0U; idx < elem_count; ++idx) {
          workspace_local_out_gm_.SetValue(dst_offset + static_cast<uint64_t>(idx), out_local.GetValue(idx));
        }
      } else {
        if (aligned_prefix != 0U) {
          AscendC::DataCopy(y_gm_[dst_offset], out_local, aligned_prefix);
          AscendC::PipeBarrier<PIPE_ALL>();
        }
        for (uint32_t idx = aligned_prefix; idx < elem_count; ++idx) {
          y_gm_.SetValue(dst_offset + static_cast<uint64_t>(idx), out_local.GetValue(idx));
        }
      }
      AscendC::PipeBarrier<PIPE_ALL>();
    }
  }

  __aicore__ inline void StoreTypedTileToOutput(AscendC::LocalTensor<T> &src, uint64_t out_offset, uint32_t elem_count)
  {
    const uint32_t align_elems = kAlignBytes / sizeof(T);
    const bool gm_aligned = (out_offset % align_elems) == 0U;
    const uint32_t aligned_prefix = gm_aligned ? ((elem_count / align_elems) * align_elems) : 0U;
    if (aligned_prefix != 0U) {
      AscendC::DataCopy(y_gm_[out_offset], src, aligned_prefix);
      AscendC::PipeBarrier<PIPE_ALL>();
    }
    for (uint32_t idx = aligned_prefix; idx < elem_count; ++idx) {
      y_gm_.SetValue(out_offset + static_cast<uint64_t>(idx), src.GetValue(idx));
    }
    AscendC::PipeBarrier<PIPE_ALL>();
  }

  __aicore__ inline void FillOutputTileWithNegInfinity(uint64_t out_offset, uint32_t elem_count)
  {
    AscendC::LocalTensor<float> sum_local = sum_buf_.Get<float>(tile_elems_);
    AscendC::Duplicate(sum_local, NegInfinity(), elem_count);
    AscendC::PipeBarrier<PIPE_V>();
    StoreOutputTile(sum_local, out_offset, elem_count);
  }

  __aicore__ inline void ProcessInnerTile(uint64_t row_base, uint32_t inner_offset, uint32_t elem_count,
                                          uint64_t out_offset)
  {
    if (elem_count == 0U) {
      return;
    }
    if (tiling_data_->reduce_count == 0U) {
      FillOutputTileWithNegInfinity(out_offset, elem_count);
      return;
    }

    AscendC::LocalTensor<T> in_local = in_buf_.Get<T>(tile_elems_);
    AscendC::LocalTensor<float> max_local = max_buf_.Get<float>(tile_elems_);
    AscendC::LocalTensor<float> sum_local = sum_buf_.Get<float>(tile_elems_);
    AscendC::LocalTensor<float> tmp_local = tmp_buf_.Get<float>(tile_elems_);

    const uint64_t first_offset = row_base + static_cast<uint64_t>(inner_offset);
    if (tiling_data_->reduce_count == 1U) {
      LoadContiguousTile(in_local, first_offset, elem_count);
      if (use_output_staging_) {
        const uint64_t dst_offset = DstOffset(out_offset);
        for (uint32_t idx = 0U; idx < elem_count; ++idx) {
          workspace_local_out_gm_.SetValue(dst_offset + static_cast<uint64_t>(idx), in_local.GetValue(idx));
        }
        AscendC::PipeBarrier<PIPE_ALL>();
      } else {
        StoreTypedTileToOutput(in_local, out_offset, elem_count);
      }
      return;
    }

    for (uint64_t reduce_idx = 0U; reduce_idx < tiling_data_->reduce_count; ++reduce_idx) {
      const uint64_t input_offset = first_offset + reduce_idx * tiling_data_->inner_size;
      const uint32_t aligned_elems = LoadContiguousTile(in_local, input_offset, elem_count);
      ConvertTileToFloat(tmp_local, in_local, aligned_elems);
      if (reduce_idx == 0U) {
        AscendC::DataCopy(max_local, tmp_local, aligned_elems);
        AscendC::PipeBarrier<PIPE_ALL>();
        continue;
      }
      AscendC::Max(max_local, max_local, tmp_local, elem_count);
      AscendC::PipeBarrier<PIPE_V>();
    }

    AscendC::Duplicate(sum_local, 0.0f, elem_count);
    AscendC::PipeBarrier<PIPE_V>();
    for (uint64_t reduce_idx = 0U; reduce_idx < tiling_data_->reduce_count; ++reduce_idx) {
      const uint64_t input_offset = first_offset + reduce_idx * tiling_data_->inner_size;
      const uint32_t aligned_elems = LoadContiguousTile(in_local, input_offset, elem_count);
      ConvertTileToFloat(tmp_local, in_local, aligned_elems);
      AscendC::Sub(tmp_local, tmp_local, max_local, elem_count);
      AscendC::PipeBarrier<PIPE_V>();
      AscendC::Exp(tmp_local, tmp_local, elem_count);
      AscendC::PipeBarrier<PIPE_V>();
      AscendC::Add(sum_local, sum_local, tmp_local, elem_count);
      AscendC::PipeBarrier<PIPE_V>();
    }

    AscendC::Ln(sum_local, sum_local, elem_count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(sum_local, sum_local, max_local, elem_count);
    AscendC::PipeBarrier<PIPE_V>();
    for (uint32_t idx = 0U; idx < elem_count; ++idx) {
      if (max_local.GetValue(idx) == NegInfinity()) {
        sum_local.SetValue(idx, NegInfinity());
      }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    StoreOutputTile(sum_local, out_offset, elem_count);
  }


  __aicore__ inline float ComputeContiguousRangeMax(uint64_t gm_offset, uint64_t elem_count)
  {
    if (elem_count == 0U) {
      return NegInfinity();
    }

    const uint32_t align_elems = GetAlignElems();
    uint64_t cur_offset = gm_offset;
    uint64_t remaining = elem_count;
    float row_max = NegInfinity();

    const uint64_t misalign = cur_offset % align_elems;
    if (misalign != 0U) {
      const uint64_t head = MinU64(remaining, static_cast<uint64_t>(align_elems) - misalign);
      UpdateRangeMaxScalar(cur_offset, head, row_max);
      cur_offset += head;
      remaining -= head;
    }

    const uint64_t vector_elems = (remaining / align_elems) * align_elems;
    if (vector_elems != 0U) {
      const float vector_max = ComputeContiguousRowMax(cur_offset, vector_elems);
      if (vector_max > row_max || vector_max != vector_max) {
        row_max = vector_max;
      }
      cur_offset += vector_elems;
      remaining -= vector_elems;
    }

    if (remaining != 0U) {
      UpdateRangeMaxScalar(cur_offset, remaining, row_max);
    }
    return row_max;
  }

  __aicore__ inline float ComputeContiguousRangeExpSum(uint64_t gm_offset, uint64_t elem_count)
  {
    if (elem_count == 0U) {
      return 0.0f;
    }

    const uint32_t align_elems = GetAlignElems();
    uint64_t cur_offset = gm_offset;
    uint64_t remaining = elem_count;
    float row_sum = 0.0f;

    const uint64_t misalign = cur_offset % align_elems;
    if (misalign != 0U) {
      const uint64_t head = MinU64(remaining, static_cast<uint64_t>(align_elems) - misalign);
      row_sum += AccumulateRangeExpSumScalar(cur_offset, head);
      cur_offset += head;
      remaining -= head;
    }

    const uint64_t vector_elems = (remaining / align_elems) * align_elems;
    if (vector_elems != 0U) {
      row_sum += ComputeContiguousRowExpSum(cur_offset, vector_elems);
      cur_offset += vector_elems;
      remaining -= vector_elems;
    }

    if (remaining != 0U) {
      row_sum += AccumulateRangeExpSumScalar(cur_offset, remaining);
    }
    return row_sum;
  }

  __aicore__ inline float ComputeContiguousRangeShiftedExpSum(uint64_t gm_offset, uint64_t elem_count, float shift)
  {
    if (elem_count == 0U) {
      return 0.0f;
    }

    const uint32_t align_elems = GetAlignElems();
    uint64_t cur_offset = gm_offset;
    uint64_t remaining = elem_count;
    float row_sum = 0.0f;

    const uint64_t misalign = cur_offset % align_elems;
    if (misalign != 0U) {
      const uint64_t head = MinU64(remaining, static_cast<uint64_t>(align_elems) - misalign);
      for (uint64_t idx = 0U; idx < head; ++idx) {
        row_sum += ApplyExpScalar(ToFloat(x_gm_.GetValue(cur_offset + idx)) - shift);
      }
      cur_offset += head;
      remaining -= head;
    }

    const uint64_t vector_elems = (remaining / align_elems) * align_elems;
    if (vector_elems != 0U) {
      row_sum += ComputeContiguousRowShiftedExpSum(cur_offset, vector_elems, shift);
      cur_offset += vector_elems;
      remaining -= vector_elems;
    }

    if (remaining != 0U) {
      for (uint64_t idx = 0U; idx < remaining; ++idx) {
        row_sum += ApplyExpScalar(ToFloat(x_gm_.GetValue(cur_offset + idx)) - shift);
      }
    }
    return row_sum;
  }

  __aicore__ inline uint32_t LoadContiguousTileFrom(const AscendC::GlobalTensor<T> &src_gm, AscendC::LocalTensor<T> &dst,
                                                    uint64_t gm_offset, uint32_t elem_count)
  {
    if (elem_count == 0U) {
      return 0U;
    }

    const uint32_t bytes = elem_count * sizeof(T);
    const uint32_t aligned_bytes = AlignUpU32(bytes, kAlignBytes);
    const uint32_t right_pad = (aligned_bytes - bytes) / sizeof(T);
    const uint32_t align_elems = kAlignBytes / sizeof(T);
    const bool gm_aligned = (gm_offset % align_elems) == 0U;

    if (gm_aligned && (bytes % kAlignBytes) == 0U) {
      AscendC::DataCopyParams copy_params;
      copy_params.blockCount = 1;
      copy_params.blockLen = static_cast<uint16_t>(bytes / kAlignBytes);
      copy_params.srcStride = 0;
      copy_params.dstStride = 0;
      AscendC::DataCopy(dst, src_gm[gm_offset], copy_params);
    } else {
      AscendC::DataCopyExtParams copy_params = {1, bytes, 0, 0, 0};
      AscendC::DataCopyPadExtParams<T> pad_params = {
          right_pad != 0U, 0, static_cast<uint8_t>(right_pad), 0};
      AscendC::DataCopyPad<T>(dst, src_gm[gm_offset], copy_params, pad_params);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    return AlignUpU32(elem_count, align_elems);
  }

  __aicore__ inline uint32_t LoadContiguousTile(AscendC::LocalTensor<T> &dst, uint64_t gm_offset, uint32_t elem_count)
  {
    return LoadContiguousTileFrom(x_gm_, dst, gm_offset, elem_count);
  }

  __aicore__ inline void ConvertTileToFloat(AscendC::LocalTensor<float> &dst, AscendC::LocalTensor<T> &src,
                                            uint32_t aligned_elems)
  {
    if constexpr (std::is_same_v<T, float>) {
      AscendC::DataCopy(dst, src, aligned_elems);
    } else {
      AscendC::Cast(dst, src, AscendC::RoundMode::CAST_NONE, aligned_elems);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
  }

  __aicore__ inline void StoreWorkspaceStablePair(uint32_t slot_idx, float partial_max, float partial_sum)
  {
    const uint64_t slot_offset = static_cast<uint64_t>(slot_idx) * kWorkspaceFloatStrideElems;
    workspace_float_gm_.SetValue(slot_offset, partial_max);
    workspace_float_gm_.SetValue(slot_offset + 1U, partial_sum);
    AscendC::PipeBarrier<PIPE_ALL>();
  }

  __aicore__ inline void LoadWorkspaceStablePair(uint32_t slot_idx, float &partial_max, float &partial_sum)
  {
    const uint64_t slot_offset = static_cast<uint64_t>(slot_idx) * kWorkspaceFloatStrideElems;
    AscendC::PipeBarrier<PIPE_ALL>();
    partial_max = workspace_float_gm_.GetValue(slot_offset);
    partial_sum = workspace_float_gm_.GetValue(slot_offset + 1U);
  }

  __aicore__ inline float ReduceMaxScalar(AscendC::LocalTensor<float> &src, uint32_t elem_count)
  {
    AscendC::LocalTensor<float> reduce_out = scalar_buf_.Get<float>(kScalarBufElems);
    AscendC::LocalTensor<float> reduce_work = work_buf_.Get<float>(work_elems_);
    AscendC::ReduceMax<float>(reduce_out[0], src, reduce_work, static_cast<int32_t>(elem_count), false);
    AscendC::PipeBarrier<PIPE_V>();
    return reduce_out.GetValue(0);
  }

  __aicore__ inline float ReduceSumScalar(AscendC::LocalTensor<float> &src, uint32_t elem_count)
  {
    AscendC::LocalTensor<float> reduce_out = scalar_buf_.Get<float>(kScalarBufElems);
    AscendC::LocalTensor<float> reduce_work = work_buf_.Get<float>(work_elems_);
    AscendC::ReduceSum<float>(reduce_out[0], src, reduce_work, static_cast<int32_t>(elem_count));
    AscendC::PipeBarrier<PIPE_V>();
    return reduce_out.GetValue(0);
  }

  __aicore__ inline void AccumulateStableContiguousRange(uint64_t gm_offset, uint64_t elem_count, float &current_max,
                                                         float &current_sum)
  {
    if (elem_count == 0U || current_max != current_max) {
      return;
    }

    AscendC::LocalTensor<T> in_local = in_buf_.Get<T>(tile_elems_);
    AscendC::LocalTensor<float> float_local = float_buf_.Get<float>(tile_elems_);

    uint64_t processed = 0U;
    while (processed < elem_count) {
      const uint32_t cur_elems = static_cast<uint32_t>(MinU64(elem_count - processed, tile_elems_));
      const uint32_t aligned_elems = LoadContiguousTile(in_local, gm_offset + processed, cur_elems);
      ConvertTileToFloat(float_local, in_local, aligned_elems);

      const float tile_max = ReduceMaxScalar(float_local, cur_elems);
      if (tile_max != tile_max) {
        current_max = tile_max;
        current_sum = 1.0f;
        return;
      }
      if (tile_max == NegInfinity()) {
        processed += cur_elems;
        continue;
      }

      AscendC::Adds(float_local, float_local, -tile_max, static_cast<int32_t>(cur_elems));
      AscendC::PipeBarrier<PIPE_V>();
      AscendC::Exp(float_local, float_local, static_cast<int32_t>(cur_elems));
      AscendC::PipeBarrier<PIPE_V>();
      const float tile_sum = ReduceSumScalar(float_local, cur_elems);
      CombineStablePartials(tile_max, tile_sum, current_max, current_sum);
      processed += cur_elems;
    }
  }

  __aicore__ inline float ApplyLnScalar(float value)
  {
    if (value <= 0.0f) {
      return NegInfinity();
    }
    AscendC::LocalTensor<float> scalar = scalar_buf_.Get<float>(kScalarBufElems);
    AscendC::Duplicate(scalar, 1.0f, kScalarBufElems);
    scalar.SetValue(0, value);
    AscendC::Ln(scalar, scalar, kScalarBufElems);
    AscendC::PipeBarrier<PIPE_V>();
    return scalar.GetValue(0);
  }

  __aicore__ inline float ApplyExpScalar(float value)
  {
    AscendC::LocalTensor<float> scalar = scalar_buf_.Get<float>(kScalarBufElems);
    AscendC::Duplicate(scalar, 0.0f, kScalarBufElems);
    scalar.SetValue(0, value);
    AscendC::Exp(scalar, scalar, kScalarBufElems);
    AscendC::PipeBarrier<PIPE_V>();
    return scalar.GetValue(0);
  }

  __aicore__ inline float ComputeContiguousRowMax(uint64_t gm_offset, uint64_t elem_count)
  {
    if (elem_count == 0U) {
      return NegInfinity();
    }

    AscendC::LocalTensor<T> in_local = in_buf_.Get<T>(tile_elems_);
    AscendC::LocalTensor<float> float_local = float_buf_.Get<float>(tile_elems_);

    float row_max = NegInfinity();
    uint64_t processed = 0U;
    while (processed < elem_count) {
      const uint32_t cur_elems = static_cast<uint32_t>(MinU64(elem_count - processed, tile_elems_));
      const uint32_t aligned_elems = LoadContiguousTile(in_local, gm_offset + processed, cur_elems);
      ConvertTileToFloat(float_local, in_local, aligned_elems);
      const float tile_max = ReduceMaxScalar(float_local, cur_elems);
      if (tile_max > row_max || tile_max != tile_max) {
        row_max = tile_max;
      }
      processed += cur_elems;
    }
    return row_max;
  }

  __aicore__ inline float ComputeContiguousRowExpSum(uint64_t gm_offset, uint64_t elem_count)
  {
    if (elem_count == 0U) {
      return 0.0f;
    }

    AscendC::LocalTensor<T> in_local = in_buf_.Get<T>(tile_elems_);
    AscendC::LocalTensor<float> float_local = float_buf_.Get<float>(tile_elems_);

    float row_sum = 0.0f;
    uint64_t processed = 0U;
    while (processed < elem_count) {
      const uint32_t cur_elems = static_cast<uint32_t>(MinU64(elem_count - processed, tile_elems_));
      const uint32_t aligned_elems = LoadContiguousTile(in_local, gm_offset + processed, cur_elems);
      ConvertTileToFloat(float_local, in_local, aligned_elems);
      AscendC::Exp(float_local, float_local, static_cast<int32_t>(cur_elems));
      AscendC::PipeBarrier<PIPE_V>();
      row_sum += ReduceSumScalar(float_local, cur_elems);
      processed += cur_elems;
    }
    return row_sum;
  }

  __aicore__ inline float ComputeContiguousRowShiftedExpSum(uint64_t gm_offset, uint64_t elem_count, float shift)
  {
    if (elem_count == 0U) {
      return 0.0f;
    }

    AscendC::LocalTensor<T> in_local = in_buf_.Get<T>(tile_elems_);
    AscendC::LocalTensor<float> float_local = float_buf_.Get<float>(tile_elems_);

    float row_sum = 0.0f;
    uint64_t processed = 0U;
    while (processed < elem_count) {
      const uint32_t cur_elems = static_cast<uint32_t>(MinU64(elem_count - processed, tile_elems_));
      const uint32_t aligned_elems = LoadContiguousTile(in_local, gm_offset + processed, cur_elems);
      ConvertTileToFloat(float_local, in_local, aligned_elems);
      AscendC::Adds(float_local, float_local, -shift, static_cast<int32_t>(cur_elems));
      AscendC::PipeBarrier<PIPE_V>();
      AscendC::Exp(float_local, float_local, static_cast<int32_t>(cur_elems));
      AscendC::PipeBarrier<PIPE_V>();
      row_sum += ReduceSumScalar(float_local, cur_elems);
      processed += cur_elems;
    }
    return row_sum;
  }

private:
  AscendC::TPipe pipe_;
  AscendC::TBuf<AscendC::TPosition::VECIN> in_buf_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> float_buf_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> max_buf_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> sum_buf_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> tmp_buf_;
  AscendC::TBuf<AscendC::TPosition::VECOUT> out_buf_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> work_buf_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> scalar_buf_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> sync_buf_;
  AscendC::GlobalTensor<T> x_gm_;
  AscendC::GlobalTensor<T> y_gm_;
  AscendC::GlobalTensor<float> workspace_float_gm_;
  AscendC::GlobalTensor<int32_t> sync_workspace_gm_;
  AscendC::GlobalTensor<T> workspace_out_gm_;
  AscendC::GlobalTensor<T> workspace_local_out_gm_;
  const optiling::ReduceLogSumExpTilingData *tiling_data_ = nullptr;
  uint32_t block_idx_ = 0U;
  uint32_t tile_elems_ = 0U;
  uint32_t work_elems_ = 0U;
  uint64_t outputs_per_core_ = 0U;
  uint64_t stage_chunk_elems_ = 0U;
  uint64_t output_begin_ = 0U;
  uint64_t output_end_ = 0U;
  uint32_t launch_block_num_ = 1U;
  bool block_active_ = true;
  bool use_output_staging_ = false;
  bool use_output_linear_partition_ = false;
};

template <typename T>
__aicore__ inline void RunConsecutiveReduce(GM_ADDR x, GM_ADDR y,
                                            const optiling::ReduceLogSumExpTilingData *tiling_data)
{
  AscendC::GlobalTensor<T> x_gm;
  AscendC::GlobalTensor<T> y_gm;

  x_gm.SetGlobalBuffer((__gm__ T *)x, tiling_data->total_numel == 0U ? 1U : tiling_data->total_numel);
  y_gm.SetGlobalBuffer((__gm__ T *)y, tiling_data->output_count == 0U ? 1U : tiling_data->output_count);

  const LogicalBlockInfo logical_block = GetLogicalBlockInfo(tiling_data->block_dim);
  if (!logical_block.active) {
    return;
  }
  const uint32_t block_idx = logical_block.block_idx;
  const uint32_t block_num = (logical_block.block_num == 0U) ? 1U : logical_block.block_num;
  uint64_t outputs_per_core =
      CeilDivU64(tiling_data->output_count, static_cast<uint64_t>(block_num));
  outputs_per_core = AlignUpU64(outputs_per_core, static_cast<uint64_t>(kAlignBytes / sizeof(T)));
  const uint64_t begin = outputs_per_core * static_cast<uint64_t>(block_idx);
  uint64_t end = begin + outputs_per_core;
  if (end > tiling_data->output_count) {
    end = tiling_data->output_count;
  }

  for (uint64_t output_linear = begin; output_linear < end; ++output_linear) {
    if (tiling_data->reduce_count == 0U) {
      y_gm.SetValue(output_linear, FromFloat<T>(NegInfinity()));
      continue;
    }

    const uint64_t outer_index = (tiling_data->inner_size == 0U) ? 0U : (output_linear / tiling_data->inner_size);
    const uint64_t inner_index = (tiling_data->inner_size == 0U) ? 0U : (output_linear % tiling_data->inner_size);
    const uint64_t base_offset = outer_index * tiling_data->reduce_count * tiling_data->inner_size + inner_index;

    float current_max = NegInfinity();
    float current_sum = 0.0f;
    for (uint64_t reduce_idx = 0U; reduce_idx < tiling_data->reduce_count; ++reduce_idx) {
      const uint64_t input_offset = base_offset + reduce_idx * tiling_data->inner_size;
      UpdateStableLogSumExp(ToFloat(x_gm.GetValue(input_offset)), current_max, current_sum);
    }
    y_gm.SetValue(output_linear, FinalizeStableLogSumExp<T>(current_max, current_sum));
  }
}

template <typename T>
__aicore__ inline void RunGenericReduce(GM_ADDR x, GM_ADDR y,
                                        const optiling::ReduceLogSumExpTilingData *tiling_data)
{
  AscendC::GlobalTensor<T> x_gm;
  AscendC::GlobalTensor<T> y_gm;

  x_gm.SetGlobalBuffer((__gm__ T *)x, tiling_data->total_numel == 0U ? 1U : tiling_data->total_numel);
  y_gm.SetGlobalBuffer((__gm__ T *)y, tiling_data->output_count == 0U ? 1U : tiling_data->output_count);

  const LogicalBlockInfo logical_block = GetLogicalBlockInfo(tiling_data->block_dim);
  if (!logical_block.active) {
    return;
  }
  const uint32_t block_idx = logical_block.block_idx;
  const uint32_t block_num = (logical_block.block_num == 0U) ? 1U : logical_block.block_num;
  uint64_t outputs_per_core =
      CeilDivU64(tiling_data->output_count, static_cast<uint64_t>(block_num));
  outputs_per_core = AlignUpU64(outputs_per_core, static_cast<uint64_t>(kAlignBytes / sizeof(T)));
  const uint64_t begin = outputs_per_core * static_cast<uint64_t>(block_idx);
  uint64_t end = begin + outputs_per_core;
  if (end > tiling_data->output_count) {
    end = tiling_data->output_count;
  }

  for (uint64_t output_linear = begin; output_linear < end; ++output_linear) {
    ReduceGenericAt(x_gm, y_gm, output_linear, tiling_data);
  }
}

template <typename T>
__aicore__ inline void DispatchKernel(GM_ADDR x, GM_ADDR y, GM_ADDR workspace,
                                      const optiling::ReduceLogSumExpTilingData *tiling_data)
{
  FastReduceLogSumExpKernel<T> fast_kernel;
  fast_kernel.Init(x, y, workspace, tiling_data);
  if (tiling_data->reduce_count == 1U) {
    fast_kernel.ProcessIdentityCopy();
    return;
  }
  if (tiling_data->mode_key == optiling::kReduceLogSumExpModeAllReduce) {
    fast_kernel.ProcessAllReduce();
    return;
  }

  if (tiling_data->mode_key == optiling::kReduceLogSumExpModeConsecutive && tiling_data->inner_size == 1U) {
    fast_kernel.ProcessLastAxis();
    fast_kernel.FinalizeStagedOutput();
    return;
  }

  if (tiling_data->mode_key == optiling::kReduceLogSumExpModeConsecutive) {
    fast_kernel.ProcessInnerAxis();
    fast_kernel.FinalizeStagedOutput();
    return;
  }
  fast_kernel.ProcessGeneric();
  fast_kernel.FinalizeStagedOutput();
}

}  // namespace

extern "C" __global__ __aicore__ void reduce_log_sum_exp(GM_ADDR x, GM_ADDR axes, GM_ADDR y, GM_ADDR workspace,
                                                         GM_ADDR tiling)
{
  (void)axes;
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
#ifdef REDUCE_LOG_SUM_EXP_KERNEL_RAW_TILING
  optiling::ReduceLogSumExpTilingData tiling_data_value;
  LoadRawTiling(tiling_data_value, tiling);
  const auto *tiling_data = &tiling_data_value;
#else
  REGISTER_TILING_DEFAULT(optiling::ReduceLogSumExpTilingData);
  GET_TILING_DATA(tiling_data_value, tiling);
  const auto *tiling_data = &tiling_data_value;
#endif

  switch (tiling_data->dtype_code) {
    case optiling::kReduceLogSumExpDtypeFp16:
      DispatchKernel<half>(x, y, workspace, tiling_data);
      return;
    case optiling::kReduceLogSumExpDtypeBf16:
      DispatchKernel<bfloat16_t>(x, y, workspace, tiling_data);
      return;
    default:
      DispatchKernel<float>(x, y, workspace, tiling_data);
      return;
  }
}

#ifndef __CCE_KT_TEST__
void reduce_log_sum_exp_do(uint32_t blockDim, void *l2ctrl, void *stream, uint8_t *x, uint8_t *axes, uint8_t *y,
                           uint8_t *workspace, uint8_t *tiling)
{
  (void)axes;
  reduce_log_sum_exp<<<blockDim, l2ctrl, stream>>>(x, axes, y, workspace, tiling);
}
#endif
