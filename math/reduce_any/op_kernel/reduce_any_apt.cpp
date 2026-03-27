#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t kMaxRank = 25;
constexpr uint32_t kReduceAnyUbAlignBytes = 32U;
constexpr uint64_t kReduceAnyAddrAlignBytes = 64ULL;
constexpr uint64_t kReduceAnyOutputCacheLineBytes = 64ULL;
constexpr uint32_t kReduceAnyPathCopy = 0;
constexpr uint32_t kReduceAnyPathContiguousTail = 1;
constexpr uint32_t kReduceAnyPathContiguousGeneric = 2;
constexpr uint32_t kReduceAnyPathGeneric = 3;

__aicore__ inline uint64_t MinU64(uint64_t lhs, uint64_t rhs)
{
    return (lhs < rhs) ? lhs : rhs;
}

__aicore__ inline uint64_t DivCeilU64(uint64_t value, uint64_t divisor)
{
    if (divisor == 0U) {
        return 0U;
    }
    return (value + divisor - 1ULL) / divisor;
}

__aicore__ inline uint32_t AlignUpU32(uint32_t value, uint32_t align)
{
    if (align == 0U) {
        return value;
    }
    const uint32_t groups = static_cast<uint32_t>(DivCeilU64(value, align));
    return groups * align;
}

__aicore__ inline uint32_t AlignDownU32(uint32_t value, uint32_t align)
{
    if (align == 0U) {
        return value;
    }
    return (value / align) * align;
}

__aicore__ inline uint32_t ClampTileU32(uint32_t value)
{
    return (value == 0U) ? 1U : value;
}

__aicore__ inline uint32_t ClampToU32(uint64_t value)
{
    return static_cast<uint32_t>(value);
}

class KernelReduceAny {
public:
    __aicore__ inline KernelReduceAny() = default;

    template <typename TilingDataT>
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const TilingDataT &tiling_data)
    {
        path_id_ = tiling_data.path_id;
        const uint32_t runtime_block_num = static_cast<uint32_t>(GetBlockNum());
        const uint32_t tiling_block_num = (tiling_data.block_dim == 0U) ? 1U : tiling_data.block_dim;
        block_dim_ = (runtime_block_num == 0U) ? tiling_block_num : runtime_block_num;
        rank_ = tiling_data.rank;
        axes_num_ = tiling_data.axes_num;
        first_axis_ = tiling_data.first_axis;
        last_axis_ = tiling_data.last_axis;
        input_num_ = tiling_data.input_num;
        output_num_ = tiling_data.output_num;
        reduce_num_ = tiling_data.reduce_num;
        outer_ = tiling_data.outer;
        inner_ = tiling_data.inner;
        tail_rows_tile_ = ClampTileU32(tiling_data.tail_rows_tile);
        tail_reduce_tile_ = ClampTileU32(tiling_data.tail_reduce_tile);
        tail_tmp_size_ = tiling_data.tail_tmp_size;
        generic_inner_tile_ = ClampTileU32(tiling_data.generic_inner_tile);
        generic_reduce_tile_ = ClampTileU32(tiling_data.generic_reduce_tile);
        generic_tmp_size_ = tiling_data.generic_tmp_size;

        for (uint32_t i = 0; i < kMaxRank; ++i) {
            dims_[i] = tiling_data.dims[i];
            strides_[i] = tiling_data.strides[i];
            axes_[i] = tiling_data.axes[i];
            reduce_mask_[i] = tiling_data.reduce_mask[i];
        }

        for (uint32_t i = 0; i < axes_num_; ++i) {
            const uint32_t axis = static_cast<uint32_t>(axes_[i]);
            reduce_dims_[i] = static_cast<uint64_t>(dims_[axis]);
            reduce_strides_[i] = static_cast<uint64_t>(strides_[axis]);
        }

        const uint64_t x_size = input_num_;
        const uint64_t y_size = (path_id_ == kReduceAnyPathCopy) ? input_num_ : output_num_;
        x_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(x), x_size);
        y_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(y), y_size);

        block_idx_ = static_cast<uint32_t>(GetBlockIdx());
        if (block_idx_ >= block_dim_) {
            work_begin_ = 0U;
            work_end_ = 0U;
            return;
        }

        const uint64_t work_items = (path_id_ == kReduceAnyPathCopy) ? input_num_ : output_num_;
        const uint64_t work_cache_lines = DivCeilU64(work_items, kReduceAnyOutputCacheLineBytes);
        if (work_cache_lines == 0U) {
            work_begin_ = 0U;
            work_end_ = 0U;
            return;
        }

        const uint64_t cache_lines_per_core = DivCeilU64(work_cache_lines, static_cast<uint64_t>(block_dim_));
        const uint64_t cache_line_begin = static_cast<uint64_t>(block_idx_) * cache_lines_per_core;
        if (cache_line_begin >= work_cache_lines) {
            work_begin_ = 0U;
            work_end_ = 0U;
            return;
        }
        const uint64_t cache_line_end = MinU64(cache_line_begin + cache_lines_per_core, work_cache_lines);
        work_begin_ = cache_line_begin * kReduceAnyOutputCacheLineBytes;
        work_end_ = MinU64(cache_line_end * kReduceAnyOutputCacheLineBytes, work_items);

        InitLocalBuffers();
    }

    __aicore__ inline void Process()
    {
        if (work_begin_ >= work_end_) {
            return;
        }

        if (path_id_ == kReduceAnyPathCopy) {
            ProcessCopy();
            return;
        }

        if (reduce_num_ == 0U) {
            ProcessEmptyReduce();
            return;
        }

        if (path_id_ == kReduceAnyPathContiguousTail) {
            ProcessContiguousTail();
            return;
        }

        if (path_id_ == kReduceAnyPathContiguousGeneric) {
            ProcessContiguousGeneric();
            return;
        }

        ProcessGeneric();
    }

private:
    __aicore__ inline void InitLocalBuffers()
    {
        if (path_id_ == kReduceAnyPathContiguousTail) {
            const uint32_t rows_tile = ClampTileU32(tail_rows_tile_);
            const uint32_t reduce_align = AlignUpU32(ClampTileU32(tail_reduce_tile_), kReduceAnyUbAlignBytes);
            const uint32_t out_align = AlignUpU32(rows_tile, kReduceAnyUbAlignBytes);
            pipe_.InitBuffer(src_buf_, rows_tile * reduce_align);
            pipe_.InitBuffer(dst_buf_, out_align * 2U);
            pipe_.InitBuffer(tmp_buf_, (tail_tmp_size_ == 0U) ? kReduceAnyUbAlignBytes : tail_tmp_size_);
            return;
        }

        if (path_id_ == kReduceAnyPathContiguousGeneric) {
            const uint32_t inner_tile = ClampTileU32(generic_inner_tile_);
            const uint32_t reduce_tile = ClampTileU32(generic_reduce_tile_);
            const uint32_t inner_align = AlignUpU32(inner_tile, kReduceAnyUbAlignBytes);
            const uint32_t out_align = AlignUpU32(inner_tile, kReduceAnyUbAlignBytes);
            pipe_.InitBuffer(src_buf_, reduce_tile * inner_align);
            pipe_.InitBuffer(dst_buf_, out_align * 2U);
            pipe_.InitBuffer(tmp_buf_, (generic_tmp_size_ == 0U) ? kReduceAnyUbAlignBytes : generic_tmp_size_);
        }
    }

    __aicore__ inline void ProcessCopy()
    {
        for (uint64_t index = work_begin_; index < work_end_; ++index) {
            y_gm_.SetValue(index, x_gm_.GetValue(index));
        }
    }

    __aicore__ inline void ProcessEmptyReduce()
    {
        for (uint64_t index = work_begin_; index < work_end_; ++index) {
            y_gm_.SetValue(index, static_cast<uint8_t>(0));
        }
    }

    __aicore__ inline void FillZeros(LocalTensor<uint8_t> &tensor, uint32_t count) const
    {
        if (count == 0U) {
            return;
        }
        LocalTensor<uint16_t> tensor_u16 = tensor.ReinterpretCast<uint16_t>();
        Duplicate(tensor_u16, static_cast<uint16_t>(0), count / 2U);
        if ((count & 1U) != 0U) {
            tensor.SetValue(count - 1U, static_cast<uint8_t>(0));
        }
    }

    __aicore__ inline void ReduceOrAccumulate(LocalTensor<uint8_t> &accum_local,
                                              LocalTensor<uint8_t> &partial_local,
                                              uint32_t count) const
    {
        const uint32_t pair_count = count / 2U;
        if (pair_count != 0U) {
            LocalTensor<uint16_t> accum_u16 = accum_local.ReinterpretCast<uint16_t>();
            LocalTensor<uint16_t> partial_u16 = partial_local.ReinterpretCast<uint16_t>();
            Or(accum_u16, accum_u16, partial_u16, static_cast<int32_t>(pair_count));
        }
        if ((count & 1U) != 0U) {
            const uint32_t tail_index = count - 1U;
            const uint8_t lhs = accum_local.GetValue(tail_index);
            const uint8_t rhs = partial_local.GetValue(tail_index);
            accum_local.SetValue(
                tail_index, (lhs != 0U || rhs != 0U) ? static_cast<uint8_t>(1) : static_cast<uint8_t>(0));
        }
    }

    __aicore__ inline void OrRowToAccum(LocalTensor<uint8_t> &accum_local,
                                        LocalTensor<uint8_t> &src_local,
                                        uint32_t src_offset,
                                        uint32_t count) const
    {
        LocalTensor<uint8_t> row_local = src_local[src_offset];
        const uint32_t pair_count = count / 2U;
        if (pair_count != 0U) {
            LocalTensor<uint16_t> accum_u16 = accum_local.ReinterpretCast<uint16_t>();
            LocalTensor<uint16_t> row_u16 = row_local.ReinterpretCast<uint16_t>();
            Or(accum_u16, accum_u16, row_u16, static_cast<int32_t>(pair_count));
        }
        if ((count & 1U) != 0U) {
            const uint32_t tail_index = count - 1U;
            const uint8_t lhs = accum_local.GetValue(tail_index);
            const uint8_t rhs = row_local.GetValue(tail_index);
            accum_local.SetValue(
                tail_index, (lhs != 0U || rhs != 0U) ? static_cast<uint8_t>(1) : static_cast<uint8_t>(0));
        }
    }

    template <typename T>
    __aicore__ inline void CopyGmRowsToLocalPad(const LocalTensor<T> &dst,
                                                const GlobalTensor<T> &src,
                                                uint32_t rows,
                                                uint32_t row_elems,
                                                uint32_t src_row_elems,
                                                uint32_t dst_row_elems,
                                                T pad_value) const
    {
        if (rows == 0U || row_elems == 0U) {
            return;
        }

        constexpr uint32_t kBlockBytes = 32U;
        const uint32_t bytes = row_elems * static_cast<uint32_t>(sizeof(T));
        const uint32_t elem_per_block = kBlockBytes / static_cast<uint32_t>(sizeof(T));
        const bool full_tile = (row_elems == dst_row_elems);
        const bool aligned = (bytes % kBlockBytes == 0U) && ((src_row_elems % elem_per_block) == 0U) &&
            ((dst_row_elems % elem_per_block) == 0U);
        if (full_tile && aligned) {
            const uint64_t src_addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(src.GetPhyAddr()));
            const uint64_t dst_addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dst.GetPhyAddr()));
            if (((src_addr & (kReduceAnyAddrAlignBytes - 1ULL)) == 0ULL) &&
                ((dst_addr & (kReduceAnyAddrAlignBytes - 1ULL)) == 0ULL)) {
                const uint32_t block_len = bytes / kBlockBytes;
                const uint32_t src_stride =
                    ((src_row_elems - row_elems) * static_cast<uint32_t>(sizeof(T))) / kBlockBytes;
                const uint32_t dst_stride =
                    ((dst_row_elems - row_elems) * static_cast<uint32_t>(sizeof(T))) / kBlockBytes;
                DataCopyParams params(static_cast<uint16_t>(rows),
                                      static_cast<uint16_t>(block_len),
                                      static_cast<uint16_t>(src_stride),
                                      static_cast<uint16_t>(dst_stride));
                DataCopy(dst, src, params);
                return;
            }
        }

        DataCopyExtParams params;
        params.blockCount = static_cast<uint16_t>(rows);
        params.blockLen = bytes;
        params.srcStride = (src_row_elems - row_elems) * static_cast<uint32_t>(sizeof(T));

        const uint32_t aligned_bytes = AlignUpU32(bytes, kBlockBytes);
        const uint32_t dst_row_bytes = dst_row_elems * static_cast<uint32_t>(sizeof(T));
        const uint32_t dst_blocks = dst_row_bytes / kBlockBytes;
        const uint32_t row_blocks = aligned_bytes / kBlockBytes;
        params.dstStride = (dst_blocks > row_blocks) ? (dst_blocks - row_blocks) : 0U;

        const uint8_t right_pad =
            static_cast<uint8_t>((aligned_bytes - bytes) / static_cast<uint32_t>(sizeof(T)));
        DataCopyPadExtParams<T> pad_params{right_pad != 0U, 0, right_pad, pad_value};
        DataCopyPad(dst, src, params, pad_params);
    }

    __aicore__ inline void CopyGmToLocal(LocalTensor<uint8_t> &dst_local,
                                         uint32_t dst_offset,
                                         uint64_t gm_offset,
                                         uint32_t count) const
    {
        LocalTensor<uint8_t> dst_view = dst_local[dst_offset];
        const uint32_t aligned_count = AlignDownU32(count, kReduceAnyUbAlignBytes);
        if (aligned_count != 0U) {
            DataCopy(dst_view, x_gm_[gm_offset], aligned_count);
        }
        for (uint32_t i = aligned_count; i < count; ++i) {
            dst_view.SetValue(i, x_gm_.GetValue(gm_offset + i));
        }
    }

    __aicore__ inline void CopyLocalToGm(uint64_t gm_offset,
                                         LocalTensor<uint8_t> &src_local,
                                         uint32_t count)
    {
        if ((gm_offset & static_cast<uint64_t>(kReduceAnyUbAlignBytes - 1U)) != 0U) {
            for (uint32_t i = 0; i < count; ++i) {
                y_gm_.SetValue(gm_offset + i, src_local.GetValue(i));
            }
            return;
        }

        const uint32_t aligned_count = AlignDownU32(count, kReduceAnyUbAlignBytes);
        if (aligned_count != 0U) {
            DataCopy(y_gm_[gm_offset], src_local, aligned_count);
        }
        for (uint32_t i = aligned_count; i < count; ++i) {
            y_gm_.SetValue(gm_offset + i, src_local.GetValue(i));
        }
    }

    __aicore__ inline uint8_t ReduceContiguousRowSmall(uint64_t gm_base, uint32_t reduce_count) const
    {
        for (uint32_t i = 0; i < reduce_count; ++i) {
            if (x_gm_.GetValue(gm_base + static_cast<uint64_t>(i)) != 0U) {
                return static_cast<uint8_t>(1);
            }
        }
        return static_cast<uint8_t>(0);
    }

    __aicore__ inline void ProcessContiguousTail()
    {
        // ReduceAny(AR) 在 reduce 宽度小于 32B 的尾归约场景上有尾元素漏算风险，这里直接走标量兜底。
        if (reduce_num_ < static_cast<uint64_t>(kReduceAnyUbAlignBytes)) {
            const uint32_t reduce_count = ClampToU32(reduce_num_);
            for (uint64_t row = work_begin_; row < work_end_; ++row) {
                const uint64_t gm_base = row * reduce_num_;
                y_gm_.SetValue(row, ReduceContiguousRowSmall(gm_base, reduce_count));
            }
            return;
        }

        const uint32_t rows_tile = ClampTileU32(tail_rows_tile_);
        const uint32_t reduce_tile = ClampTileU32(tail_reduce_tile_);
        const uint32_t out_align = AlignUpU32(rows_tile, kReduceAnyUbAlignBytes);

        LocalTensor<uint8_t> src_local = src_buf_.Get<uint8_t>();
        LocalTensor<uint8_t> dst_local = dst_buf_.Get<uint8_t>();
        LocalTensor<uint8_t> accum_local = dst_local;
        LocalTensor<uint8_t> partial_local = dst_local[out_align];
        LocalTensor<uint8_t> tmp_local = tmp_buf_.Get<uint8_t>();

        for (uint64_t row_begin = work_begin_; row_begin < work_end_; row_begin += rows_tile) {
            const uint32_t cur_rows = ClampToU32(MinU64(static_cast<uint64_t>(rows_tile), work_end_ - row_begin));
            const uint32_t cur_rows_align = AlignUpU32(cur_rows, kReduceAnyUbAlignBytes);
            FillZeros(accum_local, cur_rows_align);
            PipeBarrier<PIPE_ALL>();

            for (uint64_t reduce_begin = 0; reduce_begin < reduce_num_; reduce_begin += reduce_tile) {
                const uint32_t cur_reduce =
                    ClampToU32(MinU64(static_cast<uint64_t>(reduce_tile), reduce_num_ - reduce_begin));
                const uint32_t reduce_align = AlignUpU32(cur_reduce, kReduceAnyUbAlignBytes);

                const uint64_t gm_base = row_begin * reduce_num_ + reduce_begin;
                CopyGmRowsToLocalPad<uint8_t>(
                    src_local, x_gm_[gm_base], cur_rows, cur_reduce, ClampToU32(reduce_num_), reduce_align, 0U);
                PipeBarrier<PIPE_ALL>();

                uint32_t src_shape[2] = {cur_rows, cur_reduce};
                ReduceAny<uint8_t, Pattern::Reduce::AR, true>(partial_local, src_local, tmp_local, src_shape, true);
                PipeBarrier<PIPE_ALL>();
                ReduceOrAccumulate(accum_local, partial_local, cur_rows);
                PipeBarrier<PIPE_ALL>();
            }

            CopyLocalToGm(row_begin, accum_local, cur_rows);
            PipeBarrier<PIPE_ALL>();
        }
    }

    __aicore__ inline void ProcessContiguousGeneric()
    {
        const uint32_t inner_tile = ClampTileU32(generic_inner_tile_);
        const uint32_t reduce_tile = ClampTileU32(generic_reduce_tile_);
        const uint32_t out_align = AlignUpU32(inner_tile, kReduceAnyUbAlignBytes);

        LocalTensor<uint8_t> src_local = src_buf_.Get<uint8_t>();
        LocalTensor<uint8_t> dst_local = dst_buf_.Get<uint8_t>();
        LocalTensor<uint8_t> accum_local = dst_local;
        LocalTensor<uint8_t> partial_local = dst_local[out_align];
        LocalTensor<uint8_t> tmp_local = tmp_buf_.Get<uint8_t>();

        uint64_t out_index = work_begin_;
        while (out_index < work_end_) {
            const uint64_t outer_index = (inner_ == 0U) ? 0U : (out_index / inner_);
            const uint64_t inner_offset = (inner_ == 0U) ? 0U : (out_index % inner_);
            const uint32_t cur_inner = ClampToU32(
                MinU64(MinU64(static_cast<uint64_t>(inner_tile), inner_ - inner_offset), work_end_ - out_index));
            const uint32_t cur_inner_align = AlignUpU32(cur_inner, kReduceAnyUbAlignBytes);
            const bool use_rowwise_boundary_or = (cur_inner != inner_);

            FillZeros(accum_local, cur_inner_align);
            PipeBarrier<PIPE_ALL>();

            for (uint64_t reduce_begin = 0; reduce_begin < reduce_num_; reduce_begin += reduce_tile) {
                const uint32_t cur_reduce =
                    ClampToU32(MinU64(static_cast<uint64_t>(reduce_tile), reduce_num_ - reduce_begin));

                const uint64_t gm_base = outer_index * reduce_num_ * inner_ + reduce_begin * inner_ + inner_offset;
                CopyGmRowsToLocalPad<uint8_t>(
                    src_local, x_gm_[gm_base], cur_reduce, cur_inner, ClampToU32(inner_), cur_inner_align, 0U);
                PipeBarrier<PIPE_ALL>();

                if (use_rowwise_boundary_or) {
                    for (uint32_t row = 0; row < cur_reduce; ++row) {
                        OrRowToAccum(accum_local, src_local, row * cur_inner_align, cur_inner);
                    }
                    PipeBarrier<PIPE_ALL>();
                } else {
                    uint32_t src_shape[2] = {cur_reduce, cur_inner};
                    ReduceAny<uint8_t, Pattern::Reduce::RA, true>(partial_local, src_local, tmp_local, src_shape, true);
                    PipeBarrier<PIPE_ALL>();
                    ReduceOrAccumulate(accum_local, partial_local, cur_inner);
                    PipeBarrier<PIPE_ALL>();
                }
            }

            CopyLocalToGm(out_index, accum_local, cur_inner);
            PipeBarrier<PIPE_ALL>();
            out_index += cur_inner;
        }
    }

    __aicore__ inline uint64_t BuildBaseOffset(uint64_t out_index) const
    {
        if (rank_ == 0U || output_num_ == 0U) {
            return 0U;
        }

        uint64_t remaining = out_index;
        uint64_t base_offset = 0U;
        for (int32_t dim = static_cast<int32_t>(rank_) - 1; dim >= 0; --dim) {
            if (reduce_mask_[static_cast<uint32_t>(dim)] != 0) {
                continue;
            }
            const int64_t dim_size = dims_[static_cast<uint32_t>(dim)];
            if (dim_size == 0) {
                continue;
            }
            const uint64_t index = remaining % static_cast<uint64_t>(dim_size);
            remaining /= static_cast<uint64_t>(dim_size);
            base_offset += index * static_cast<uint64_t>(strides_[static_cast<uint32_t>(dim)]);
        }
        return base_offset;
    }

    __aicore__ inline bool ReduceOneAxisByBase(uint64_t base_offset, uint32_t axis_idx) const
    {
        uint64_t current_offset = base_offset;
        const uint64_t reduce_dim = reduce_dims_[axis_idx];
        const uint64_t reduce_stride = reduce_strides_[axis_idx];
        for (uint64_t reduce_index = 0; reduce_index < reduce_dim; ++reduce_index) {
            if (x_gm_.GetValue(current_offset) != 0U) {
                return true;
            }
            current_offset += reduce_stride;
        }
        return false;
    }

    __aicore__ inline bool ReduceTwoAxesByBase(uint64_t base_offset, uint32_t first_axis_idx) const
    {
        const uint64_t outer_dim = reduce_dims_[first_axis_idx];
        const uint64_t inner_dim = reduce_dims_[first_axis_idx + 1U];
        const uint64_t outer_stride = reduce_strides_[first_axis_idx];
        const uint64_t inner_stride = reduce_strides_[first_axis_idx + 1U];
        uint64_t outer_offset = base_offset;
        for (uint64_t outer_index = 0; outer_index < outer_dim; ++outer_index) {
            uint64_t current_offset = outer_offset;
            for (uint64_t inner_index = 0; inner_index < inner_dim; ++inner_index) {
                if (x_gm_.GetValue(current_offset) != 0U) {
                    return true;
                }
                current_offset += inner_stride;
            }
            outer_offset += outer_stride;
        }
        return false;
    }

    __aicore__ inline bool ReduceGenericPrefixByBase(uint64_t base_offset, uint32_t prefix_axes_num) const
    {
        if (prefix_axes_num == 0U) {
            return ReduceTwoAxesByBase(base_offset, 0U);
        }

        uint64_t current_offset = base_offset;
        uint64_t reduce_indices[kMaxRank] = {0};

        while (true) {
            if (ReduceTwoAxesByBase(current_offset, prefix_axes_num)) {
                return true;
            }

            int32_t axis_pos = static_cast<int32_t>(prefix_axes_num) - 1;
            while (axis_pos >= 0) {
                const uint32_t axis_idx = static_cast<uint32_t>(axis_pos);
                const uint64_t next = reduce_indices[axis_idx] + 1U;
                if (next < reduce_dims_[axis_idx]) {
                    reduce_indices[axis_idx] = next;
                    current_offset += reduce_strides_[axis_idx];
                    break;
                }

                current_offset -= reduce_indices[axis_idx] * reduce_strides_[axis_idx];
                reduce_indices[axis_idx] = 0U;
                --axis_pos;
            }

            if (axis_pos < 0) {
                break;
            }
        }
        return false;
    }

    __aicore__ inline bool ReduceGenericOneByBase(uint64_t base_offset) const
    {
        if (axes_num_ == 1U) {
            return ReduceOneAxisByBase(base_offset, 0U);
        }
        if (axes_num_ == 2U) {
            return ReduceTwoAxesByBase(base_offset, 0U);
        }
        // 高维非连续归约时，将最后两轴交给紧凑双层循环，前缀轴再做通用枚举，减少最深层分支开销。
        const uint32_t prefix_axes_num = axes_num_ - 2U;
        return ReduceGenericPrefixByBase(base_offset, prefix_axes_num);
    }

    __aicore__ inline bool ReduceGenericOne(uint64_t out_index) const
    {
        return ReduceGenericOneByBase(BuildBaseOffset(out_index));
    }

    __aicore__ inline void ProcessGeneric()
    {
        if (inner_ > 1U) {
            uint64_t out_index = work_begin_;
            while (out_index < work_end_) {
                const uint64_t inner_offset = out_index % inner_;
                const uint32_t cur_inner = ClampToU32(
                    MinU64(work_end_ - out_index, static_cast<uint64_t>(inner_ - inner_offset)));
                const uint64_t group_begin = out_index - inner_offset;
                const uint64_t group_base = BuildBaseOffset(group_begin);
                for (uint32_t i = 0; i < cur_inner; ++i) {
                    const uint8_t value = ReduceGenericOneByBase(group_base + inner_offset + static_cast<uint64_t>(i))
                        ? static_cast<uint8_t>(1)
                        : static_cast<uint8_t>(0);
                    y_gm_.SetValue(out_index + static_cast<uint64_t>(i), value);
                }
                out_index += static_cast<uint64_t>(cur_inner);
            }
            return;
        }

        for (uint64_t out_index = work_begin_; out_index < work_end_; ++out_index) {
            const uint8_t value = ReduceGenericOne(out_index) ? static_cast<uint8_t>(1) : static_cast<uint8_t>(0);
            y_gm_.SetValue(out_index, value);
        }
    }

private:
    TPipe pipe_;
    TBuf<QuePosition::VECCALC> src_buf_;
    TBuf<QuePosition::VECCALC> dst_buf_;
    TBuf<QuePosition::VECCALC> tmp_buf_;

    GlobalTensor<uint8_t> x_gm_;
    GlobalTensor<uint8_t> y_gm_;

    int64_t dims_[kMaxRank] = {0};
    int64_t strides_[kMaxRank] = {0};
    int64_t axes_[kMaxRank] = {0};
    int64_t reduce_mask_[kMaxRank] = {0};
    uint64_t reduce_dims_[kMaxRank] = {0};
    uint64_t reduce_strides_[kMaxRank] = {0};

    uint32_t path_id_ = 0U;
    uint32_t block_dim_ = 1U;
    uint32_t block_idx_ = 0U;
    uint32_t rank_ = 0U;
    uint32_t axes_num_ = 0U;
    uint32_t first_axis_ = 0U;
    uint32_t last_axis_ = 0U;
    uint32_t tail_rows_tile_ = 1U;
    uint32_t tail_reduce_tile_ = 1U;
    uint32_t tail_tmp_size_ = 0U;
    uint32_t generic_inner_tile_ = 1U;
    uint32_t generic_reduce_tile_ = 1U;
    uint32_t generic_tmp_size_ = 0U;

    uint64_t input_num_ = 0U;
    uint64_t output_num_ = 0U;
    uint64_t reduce_num_ = 1U;
    uint64_t outer_ = 1U;
    uint64_t inner_ = 1U;
    uint64_t work_begin_ = 0U;
    uint64_t work_end_ = 0U;
};
}  // namespace

extern "C" __global__ __aicore__ void reduce_any(GM_ADDR x,
                                                 GM_ADDR axes,
                                                 GM_ADDR y,
                                                 GM_ADDR workspace,
                                                 GM_ADDR tiling)
{
    (void)axes;
    (void)workspace;
    GET_TILING_DATA(tiling_data, tiling);
    KernelReduceAny kernel;
    kernel.Init(x, y, tiling_data);
    kernel.Process();
}
