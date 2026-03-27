#include <cstdint>
#include <type_traits>

#include "kernel_operator.h"

namespace {
constexpr uint32_t REDUCE_STD_WITH_MEAN_MAX_DIMS = 16U;
constexpr uint32_t REDUCE_STD_WITH_MEAN_SMALL_INNER_LIMIT = 16U;
constexpr uint32_t REDUCE_STD_WITH_MEAN_SMALL_GROUP_LIMIT = 16U;

__aicore__ inline float BitsToFloat(uint32_t bits)
{
    union {
        uint32_t u;
        float f;
    } value {bits};
    return value.f;
}

__aicore__ inline float RoundToBf16RneFloat(float value)
{
    if (value != value) {
        return BitsToFloat(0x7FC00000U);
    }

    union {
        float f;
        uint32_t u;
    } bits {value};
    const uint32_t lsb = (bits.u >> 16) & 1U;
    const uint32_t roundingBias = 0x7FFFU + lsb;
    const uint32_t rounded = (bits.u + roundingBias) & 0xFFFF0000U;
    return BitsToFloat(rounded);
}

template <typename T>
__aicore__ inline float ScalarToFloat(T value)
{
    return static_cast<float>(value);
}

template <>
__aicore__ inline float ScalarToFloat<bfloat16_t>(bfloat16_t value)
{
    return AscendC::ToFloat(value);
}

template <typename T>
__aicore__ inline T FloatToScalar(float value)
{
    return static_cast<T>(value);
}

template <>
__aicore__ inline bfloat16_t FloatToScalar<bfloat16_t>(float value)
{
    return AscendC::ToBfloat16(RoundToBf16RneFloat(value));
}

template <typename T, typename TilingType>
class KernelReduceStdWithMean {
public:
    __aicore__ inline KernelReduceStdWithMean() = default;

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR mean, GM_ADDR y,
                                GM_ADDR workspace,
                                const TilingType &tilingData)
    {
        tiling = &tilingData;
        xGm.SetGlobalBuffer((__gm__ T *)x, tiling->totalElems);
        meanGm.SetGlobalBuffer((__gm__ T *)mean, tiling->totalElems);
        yGm.SetGlobalBuffer((__gm__ T *)y, tiling->outputElems);
        pipe.InitBuffer(xBuf, tiling->tileElems * sizeof(T));
        pipe.InitBuffer(meanBuf, tiling->tileElems * sizeof(T));
        pipe.InitBuffer(outBuf, GetOutputTileElems() * sizeof(T));
        pipe.InitBuffer(calcBuf0, tiling->tileElems * sizeof(float));
        pipe.InitBuffer(calcBuf1, tiling->tileElems * sizeof(float));
        pipe.InitBuffer(calcBuf2, tiling->tileElems * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        const uint32_t coreNum = tiling->usedCoreNum == 0U ? 1U : tiling->usedCoreNum;
        const uint32_t blockIdx = AscendC::GetBlockIdx();
        if (blockIdx >= coreNum) {
            return;
        }

        const uint64_t chunk = (tiling->outputElems + coreNum - 1U) / coreNum;
        const uint64_t begin = chunk * blockIdx;
        const uint64_t end = begin + chunk > tiling->outputElems ? tiling->outputElems : begin + chunk;
        if (begin >= end) {
            return;
        }

        if (tiling->isContiguous != 0U) {
            ProcessContiguous(begin, end);
        } else if (tiling->isReduceMiddleContiguous != 0U) {
            ProcessMiddleContiguous(begin, end);
        } else if (tiling->isReducePrefix != 0U) {
            ProcessPrefix(begin, end);
        } else if (tiling->reduceCount != 0U && tiling->reduceStride[tiling->reduceCount - 1U] == 1U) {
            ProcessGenericTail(begin, end);
        } else {
            ProcessGeneric(begin, end);
        }
    }

private:
    __aicore__ inline void LoadLocal(const AscendC::LocalTensor<T> &local,
                                     AscendC::GlobalTensor<T> &global,
                                     uint64_t offset,
                                     uint32_t count)
    {
        if (count == 0U) {
            return;
        }

        if (count < tiling->alignElems) {
            AscendC::DataCopyExtParams copyParams = {
                1,
                static_cast<uint32_t>(count * sizeof(T)),
                0,
                0,
                0
            };
            AscendC::DataCopyPadExtParams<T> padParams = {
                true,
                0,
                static_cast<uint8_t>(tiling->alignElems - count),
                0
            };
            AscendC::DataCopyPad(local, global[offset], copyParams, padParams);
            return;
        }

        uint32_t done = 0U;
        const uint32_t bulk = (count / tiling->alignElems) * tiling->alignElems;
        if (bulk > 0U) {
            if ((offset % tiling->alignElems) == 0U) {
                AscendC::DataCopy(local, global[offset], bulk);
            } else {
                // 连续主体即使源地址不对齐，也尽量走 DMA，尾巴再用标量补齐。
                AscendC::DataCopyExtParams copyParams = {
                    1,
                    static_cast<uint32_t>(bulk * sizeof(T)),
                    0,
                    0,
                    0
                };
                AscendC::DataCopyPadExtParams<T> padParams = {true, 0, 0, 0};
                AscendC::DataCopyPad(local, global[offset], copyParams, padParams);
            }
            done = bulk;
        }

        for (uint32_t i = done; i < count; ++i) {
            local.SetValue(i, global.GetValue(offset + i));
        }
    }

    __aicore__ inline void AccumulateScalarSquareRange(const AscendC::LocalTensor<T> &xLocal,
                                                       const AscendC::LocalTensor<T> &meanLocal,
                                                       uint32_t begin,
                                                       uint32_t count,
                                                       float &sum,
                                                       float &compensation)
    {
        for (uint32_t i = begin; i < count; ++i) {
            const float diff = ScalarToFloat(xLocal.GetValue(i)) - ScalarToFloat(meanLocal.GetValue(i));
            const float value = diff * diff;
            if constexpr (std::is_same_v<T, bfloat16_t>) {
                const float corrected = value - compensation;
                const float next = sum + corrected;
                compensation = (next - sum) - corrected;
                sum = next;
            } else {
                sum += value;
            }
        }
    }

    __aicore__ inline float ReduceFloatVector(AscendC::LocalTensor<float> src,
                                              AscendC::LocalTensor<float> dst,
                                              AscendC::LocalTensor<float> work,
                                              uint32_t count)
    {
        if (count == 0U) {
            return 0.0f;
        }
        AscendC::ReduceSum<float>(dst, src, work, static_cast<int32_t>(count));
        AscendC::PipeBarrier<PIPE_V>();
        return dst.GetValue(0);
    }

    __aicore__ inline float ReduceTileSquareSum(const AscendC::LocalTensor<T> &xLocal,
                                                const AscendC::LocalTensor<T> &meanLocal,
        uint32_t count)
    {
        float sum = 0.0f;
        float compensation = 0.0f;
        const uint32_t vecCount = (count / tiling->alignElems) * tiling->alignElems;
        const bool useVector = vecCount != 0U;
        if (!useVector) {
            AccumulateScalarSquareRange(xLocal, meanLocal, 0U, count, sum, compensation);
            return sum;
        }

        AscendC::LocalTensor<float> calc0 = calcBuf0.Get<float>();
        AscendC::LocalTensor<float> calc1 = calcBuf1.Get<float>();
        AscendC::LocalTensor<float> calc2 = calcBuf2.Get<float>();

        if constexpr (std::is_same_v<T, float>) {
            AscendC::Sub(calc0, xLocal, meanLocal, vecCount);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(calc1, calc0, calc0, vecCount);
            AscendC::PipeBarrier<PIPE_V>();
        } else {
            AscendC::Cast(calc0, xLocal, AscendC::RoundMode::CAST_NONE, vecCount);
            AscendC::Cast(calc1, meanLocal, AscendC::RoundMode::CAST_NONE, vecCount);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Sub(calc0, calc0, calc1, vecCount);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(calc1, calc0, calc0, vecCount);
            AscendC::PipeBarrier<PIPE_V>();
        }

        sum = ReduceFloatVector(calc1, calc0, calc2, vecCount);
        if (vecCount < count) {
            AccumulateScalarSquareRange(xLocal, meanLocal, vecCount, count, sum, compensation);
        }
        return sum;
    }

    __aicore__ inline float Finalize(float sum)
    {
        const float variance = sum * tiling->invDenom;
        AscendC::LocalTensor<float> calc0 = calcBuf0.Get<float>();
        AscendC::LocalTensor<float> calc1 = calcBuf1.Get<float>();
        if (tiling->invert != 0U) {
            const float inputValue = variance + tiling->epsilon;
            calc0.SetValue(0, inputValue);
            AscendC::Rsqrt(calc1, calc0, 1);
            AscendC::PipeBarrier<PIPE_V>();
            float rsqrtValue = calc1.GetValue(0);
            rsqrtValue = rsqrtValue * (1.5f - 0.5f * inputValue * rsqrtValue * rsqrtValue);
            rsqrtValue = rsqrtValue * (1.5f - 0.5f * inputValue * rsqrtValue * rsqrtValue);
            rsqrtValue = rsqrtValue * (1.5f - 0.5f * inputValue * rsqrtValue * rsqrtValue);
            return rsqrtValue;
        }
        calc0.SetValue(0, variance);
        AscendC::Sqrt(calc1, calc0, 1);
        AscendC::PipeBarrier<PIPE_V>();
        return calc1.GetValue(0);
    }

    __aicore__ inline uint32_t GetOutputTileElems() const
    {
        constexpr uint32_t kStoreLines = 8U;
        return tiling->alignElems * kStoreLines;
    }

    __aicore__ inline void StoreOutputTileScalar(uint64_t outOffset,
                                                 const AscendC::LocalTensor<T> &outLocal,
                                                 uint32_t localBase,
                                                 uint32_t count)
    {
        if (count == 0U) {
            return;
        }

        const uint64_t gmSize = yGm.GetSize();
        if (gmSize == 0U || outOffset >= gmSize) {
            return;
        }

        uint32_t toWrite = count;
        const uint64_t remain = gmSize - outOffset;
        if (static_cast<uint64_t>(toWrite) > remain) {
            toWrite = static_cast<uint32_t>(remain);
        }
        if (toWrite == 0U) {
            return;
        }

        AscendC::PipeBarrier<PIPE_ALL>();
        for (uint32_t i = 0U; i < toWrite; ++i) {
            yGm.SetValue(outOffset + static_cast<uint64_t>(i), outLocal.GetValue(localBase + i));
        }

        constexpr uint64_t kCacheLineBytes = 64ULL;
        const uint32_t cacheLineElems = static_cast<uint32_t>(kCacheLineBytes / sizeof(T));
        const uint64_t touchedBytes = static_cast<uint64_t>(toWrite) * sizeof(T);
        const uint64_t writeStartBytes = outOffset * static_cast<uint64_t>(sizeof(T));
        const uint64_t lineCount = ((writeStartBytes & (kCacheLineBytes - 1ULL)) + touchedBytes +
                                    (kCacheLineBytes - 1ULL)) /
                                   kCacheLineBytes;
        for (uint64_t line = 0U; line < lineCount; ++line) {
            AscendC::DataCacheCleanAndInvalid<T,
                                              AscendC::CacheLine::SINGLE_CACHE_LINE,
                                              AscendC::DcciDst::CACHELINE_OUT>(
                yGm[outOffset + line * cacheLineElems]);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void StoreOutputTile(uint64_t outOffset,
                                           const AscendC::LocalTensor<T> &outLocal,
                                           uint32_t count)
    {
        if (count == 0U) {
            return;
        }

        AscendC::PipeBarrier<PIPE_ALL>();
        const uint32_t bytes = count * sizeof(T);
        if ((outOffset % tiling->alignElems) == 0U && (count % tiling->alignElems) == 0U) {
            AscendC::DataCopy(yGm[outOffset], outLocal, count);
            AscendC::PipeBarrier<PIPE_MTE3>();
            return;
        }

        const uint64_t gmSize = yGm.GetSize();
        if (gmSize != 0U) {
            if (outOffset >= gmSize) {
                return;
            }
            const uint64_t gmBytes = gmSize * static_cast<uint64_t>(sizeof(T));
            const uint64_t startBytes = outOffset * static_cast<uint64_t>(sizeof(T));
            const uint64_t endBytes = startBytes + static_cast<uint64_t>(bytes);
            const uint64_t alignedEndBytes = (endBytes + 31ULL) & ~31ULL;
            if (alignedEndBytes > gmBytes) {
                const uint32_t valid = static_cast<uint32_t>(gmSize - outOffset);
                uint32_t toWrite = count < valid ? count : valid;
                uint64_t writeOffset = outOffset;
                uint32_t localBase = 0U;
                constexpr uint64_t kCacheLineBytes = 64ULL;
                const uint32_t cacheLineElems = static_cast<uint32_t>(kCacheLineBytes / sizeof(T));
                if ((writeOffset % cacheLineElems) == 0U && toWrite > cacheLineElems) {
                    const uint32_t prefixElems = (toWrite / cacheLineElems) * cacheLineElems;
                    if (prefixElems > 0U && prefixElems < toWrite) {
                        AscendC::DataCopy(yGm[writeOffset], outLocal, prefixElems);
                        AscendC::PipeBarrier<PIPE_MTE3>();
                        writeOffset += prefixElems;
                        localBase += prefixElems;
                        toWrite -= prefixElems;
                    }
                }
                AscendC::PipeBarrier<PIPE_ALL>();
                for (uint32_t i = 0; i < toWrite; ++i) {
                    yGm.SetValue(writeOffset + static_cast<uint64_t>(i), outLocal.GetValue(localBase + i));
                }
                const uint64_t touchedBytes = static_cast<uint64_t>(toWrite) * sizeof(T);
                const uint64_t writeStartBytes = writeOffset * static_cast<uint64_t>(sizeof(T));
                const uint64_t lineCount = ((writeStartBytes & (kCacheLineBytes - 1ULL)) + touchedBytes +
                                            (kCacheLineBytes - 1ULL)) /
                                           kCacheLineBytes;
                for (uint64_t line = 0; line < lineCount; ++line) {
                    AscendC::DataCacheCleanAndInvalid<T,
                                                      AscendC::CacheLine::SINGLE_CACHE_LINE,
                                                      AscendC::DcciDst::CACHELINE_OUT>(
                        yGm[writeOffset + line * cacheLineElems]);
                }
                AscendC::PipeBarrier<PIPE_ALL>();
                return;
            }
        }

        AscendC::DataCopyExtParams copyParams = {1, bytes, 0, 0, 0};
        AscendC::DataCopyPad(yGm[outOffset], outLocal, copyParams);
        AscendC::PipeBarrier<PIPE_MTE3>();
    }

    __aicore__ inline uint64_t CalcKeepOffset(uint64_t outIdx) const
    {
        uint64_t baseOffset = 0;
        for (uint32_t i = tiling->keepCount; i > 0; --i) {
            const uint32_t idx = i - 1U;
            const uint64_t dim = tiling->keepShape[idx];
            const uint64_t coord = dim == 0U ? 0U : (outIdx % dim);
            outIdx = dim == 0U ? 0U : (outIdx / dim);
            baseOffset += coord * tiling->keepStride[idx];
        }
        return baseOffset;
    }

    __aicore__ inline uint64_t CalcReduceOffset(uint64_t reduceIdx) const
    {
        uint64_t reduceOffset = 0;
        for (uint32_t i = tiling->reduceCount; i > 0; --i) {
            const uint32_t idx = i - 1U;
            const uint64_t dim = tiling->reduceShape[idx];
            const uint64_t coord = dim == 0U ? 0U : (reduceIdx % dim);
            reduceIdx = dim == 0U ? 0U : (reduceIdx / dim);
            reduceOffset += coord * tiling->reduceStride[idx];
        }
        return reduceOffset;
    }

    __aicore__ inline void ProcessContiguous(uint64_t begin, uint64_t end)
    {
        AscendC::LocalTensor<T> outLocal = outBuf.Get<T>();
        const uint32_t outTileElems = GetOutputTileElems();
        uint32_t localCount = 0U;
        uint64_t localOffset = begin;
        for (uint64_t outIdx = begin; outIdx < end; ++outIdx) {
            const uint64_t baseOffset = outIdx * tiling->reduceElems;
            uint64_t processed = 0;
            float sum = 0.0f;

            while (processed < tiling->reduceElems) {
                const uint64_t remain = tiling->reduceElems - processed;
                const uint32_t cur =
                    remain > tiling->tileElems ? tiling->tileElems : static_cast<uint32_t>(remain);

                AscendC::LocalTensor<T> xLocal = xBuf.Get<T>();
                AscendC::LocalTensor<T> meanLocal = meanBuf.Get<T>();
                LoadLocal(xLocal, xGm, baseOffset + processed, cur);
                LoadLocal(meanLocal, meanGm, baseOffset + processed, cur);
                AscendC::PipeBarrier<PIPE_ALL>();
                sum += ReduceTileSquareSum(xLocal, meanLocal, cur);
                processed += cur;
            }

            if (localCount == 0U) {
                localOffset = outIdx;
            }
            outLocal.SetValue(localCount++, FloatToScalar<T>(Finalize(sum)));
            if (localCount == outTileElems) {
                StoreOutputTile(localOffset, outLocal, localCount);
                localCount = 0U;
            }
        }

        if (localCount != 0U) {
            StoreOutputTile(localOffset, outLocal, localCount);
        }
    }

    __aicore__ inline void ProcessPrefix(uint64_t begin, uint64_t end)
    {
        AscendC::LocalTensor<T> xLocal = xBuf.Get<T>();
        AscendC::LocalTensor<T> meanLocal = meanBuf.Get<T>();
        AscendC::LocalTensor<T> outLocal = outBuf.Get<T>();
        AscendC::LocalTensor<float> calc0 = calcBuf0.Get<float>();
        AscendC::LocalTensor<float> calc1 = calcBuf1.Get<float>();
        AscendC::LocalTensor<float> accum = calcBuf2.Get<float>();
        const uint32_t outTileElems = GetOutputTileElems();

        for (uint64_t outOffset = begin; outOffset < end; outOffset += outTileElems) {
            const uint32_t curOut =
                static_cast<uint32_t>((end - outOffset) > outTileElems ? outTileElems : (end - outOffset));
            const uint32_t vecCount = (curOut / tiling->alignElems) * tiling->alignElems;

            AscendC::Duplicate(accum, 0.0f, curOut);
            AscendC::PipeBarrier<PIPE_V>();

            for (uint64_t reduceIdx = 0; reduceIdx < tiling->reduceElems; ++reduceIdx) {
                const uint64_t gmOffset = reduceIdx * tiling->outputElems + outOffset;
                LoadLocal(xLocal, xGm, gmOffset, curOut);
                LoadLocal(meanLocal, meanGm, gmOffset, curOut);
                AscendC::PipeBarrier<PIPE_ALL>();

                if (vecCount != 0U) {
                    if constexpr (std::is_same_v<T, float>) {
                        AscendC::Sub(calc0, xLocal, meanLocal, vecCount);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Mul(calc0, calc0, calc0, vecCount);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Add(accum, accum, calc0, vecCount);
                        AscendC::PipeBarrier<PIPE_V>();
                    } else {
                        AscendC::Cast(calc0, xLocal, AscendC::RoundMode::CAST_NONE, vecCount);
                        AscendC::Cast(calc1, meanLocal, AscendC::RoundMode::CAST_NONE, vecCount);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Sub(calc0, calc0, calc1, vecCount);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Mul(calc0, calc0, calc0, vecCount);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Add(accum, accum, calc0, vecCount);
                        AscendC::PipeBarrier<PIPE_V>();
                    }
                }

                for (uint32_t i = vecCount; i < curOut; ++i) {
                    const float diff = ScalarToFloat(xLocal.GetValue(i)) - ScalarToFloat(meanLocal.GetValue(i));
                    accum.SetValue(i, accum.GetValue(i) + diff * diff);
                }
            }

            if (vecCount != 0U) {
                AscendC::Muls(calc0, accum, tiling->invDenom, vecCount);
                AscendC::PipeBarrier<PIPE_V>();
                if (tiling->invert != 0U) {
                    AscendC::Adds(calc0, calc0, tiling->epsilon, vecCount);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Rsqrt(calc1, calc0, vecCount);
                    AscendC::PipeBarrier<PIPE_V>();
                    for (uint32_t iter = 0; iter < 3U; ++iter) {
                        AscendC::Mul(accum, calc1, calc1, vecCount);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Mul(accum, accum, calc0, vecCount);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Muls(accum, accum, -0.5f, vecCount);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Adds(accum, accum, 1.5f, vecCount);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Mul(calc1, calc1, accum, vecCount);
                        AscendC::PipeBarrier<PIPE_V>();
                    }
                } else {
                    AscendC::Sqrt(calc1, calc0, vecCount);
                    AscendC::PipeBarrier<PIPE_V>();
                }

                if constexpr (std::is_same_v<T, float>) {
                    AscendC::DataCopy(outLocal, calc1, vecCount);
                } else {
                    AscendC::Cast(outLocal, calc1, AscendC::RoundMode::CAST_RINT, vecCount);
                }
                AscendC::PipeBarrier<PIPE_ALL>();
            }

            for (uint32_t i = vecCount; i < curOut; ++i) {
                outLocal.SetValue(i, FloatToScalar<T>(Finalize(accum.GetValue(i))));
            }
            StoreOutputTile(outOffset, outLocal, curOut);
        }
    }

    __aicore__ inline void ProcessMiddleContiguous(uint64_t begin, uint64_t end)
    {
        if (tiling->innerElems <= REDUCE_STD_WITH_MEAN_SMALL_INNER_LIMIT) {
            ProcessMiddleContiguousSmallInner(begin, end);
            return;
        }

        AscendC::LocalTensor<T> xLocal = xBuf.Get<T>();
        AscendC::LocalTensor<T> meanLocal = meanBuf.Get<T>();
        AscendC::LocalTensor<T> outLocal = outBuf.Get<T>();
        AscendC::LocalTensor<float> calc0 = calcBuf0.Get<float>();
        AscendC::LocalTensor<float> calc1 = calcBuf1.Get<float>();
        AscendC::LocalTensor<float> accum = calcBuf2.Get<float>();
        const uint32_t outTileElems = GetOutputTileElems();

        const uint64_t beginOuter = begin / tiling->innerElems;
        const uint64_t endOuter = (end + tiling->innerElems - 1U) / tiling->innerElems;
        for (uint64_t outerIdx = beginOuter; outerIdx < endOuter; ++outerIdx) {
            const uint64_t outerBase = outerIdx * tiling->reduceElems * tiling->innerElems;
            const uint64_t outBase = outerIdx * tiling->innerElems;
            const uint64_t rowBegin = outBase;
            const uint64_t rowEnd = rowBegin + tiling->innerElems;
            const uint64_t innerBegin = begin > rowBegin ? (begin - rowBegin) : 0U;
            const uint64_t innerEnd = end < rowEnd ? (end - rowBegin) : tiling->innerElems;
            if (innerBegin >= innerEnd) {
                continue;
            }

            for (uint64_t innerOffset = innerBegin; innerOffset < innerEnd; innerOffset += outTileElems) {
                const uint32_t curInner = static_cast<uint32_t>(
                    (innerEnd - innerOffset) > outTileElems ? outTileElems : (innerEnd - innerOffset));
                const uint32_t vecCount = (curInner / tiling->alignElems) * tiling->alignElems;

                AscendC::Duplicate(accum, 0.0f, curInner);
                AscendC::PipeBarrier<PIPE_V>();

                for (uint64_t reduceIdx = 0U; reduceIdx < tiling->reduceElems; ++reduceIdx) {
                    const uint64_t gmOffset = outerBase + reduceIdx * tiling->innerElems + innerOffset;
                    LoadLocal(xLocal, xGm, gmOffset, curInner);
                    LoadLocal(meanLocal, meanGm, gmOffset, curInner);
                    AscendC::PipeBarrier<PIPE_ALL>();

                    if (vecCount != 0U) {
                        if constexpr (std::is_same_v<T, float>) {
                            AscendC::Sub(calc0, xLocal, meanLocal, vecCount);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Mul(calc0, calc0, calc0, vecCount);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Add(accum, accum, calc0, vecCount);
                            AscendC::PipeBarrier<PIPE_V>();
                        } else {
                            AscendC::Cast(calc0, xLocal, AscendC::RoundMode::CAST_NONE, vecCount);
                            AscendC::Cast(calc1, meanLocal, AscendC::RoundMode::CAST_NONE, vecCount);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Sub(calc0, calc0, calc1, vecCount);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Mul(calc0, calc0, calc0, vecCount);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Add(accum, accum, calc0, vecCount);
                            AscendC::PipeBarrier<PIPE_V>();
                        }
                    }

                    for (uint32_t i = vecCount; i < curInner; ++i) {
                        const float diff = ScalarToFloat(xLocal.GetValue(i)) - ScalarToFloat(meanLocal.GetValue(i));
                        accum.SetValue(i, accum.GetValue(i) + diff * diff);
                    }
                }

                if (vecCount != 0U) {
                    AscendC::Muls(calc0, accum, tiling->invDenom, vecCount);
                    AscendC::PipeBarrier<PIPE_V>();
                    if (tiling->invert != 0U) {
                        AscendC::Adds(calc0, calc0, tiling->epsilon, vecCount);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Rsqrt(calc1, calc0, vecCount);
                        AscendC::PipeBarrier<PIPE_V>();
                        for (uint32_t iter = 0; iter < 3U; ++iter) {
                            AscendC::Mul(accum, calc1, calc1, vecCount);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Mul(accum, accum, calc0, vecCount);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Muls(accum, accum, -0.5f, vecCount);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Adds(accum, accum, 1.5f, vecCount);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Mul(calc1, calc1, accum, vecCount);
                            AscendC::PipeBarrier<PIPE_V>();
                        }
                    } else {
                        AscendC::Sqrt(calc1, calc0, vecCount);
                        AscendC::PipeBarrier<PIPE_V>();
                    }

                    if constexpr (std::is_same_v<T, float>) {
                        AscendC::DataCopy(outLocal, calc1, vecCount);
                    } else {
                        AscendC::Cast(outLocal, calc1, AscendC::RoundMode::CAST_RINT, vecCount);
                    }
                    AscendC::PipeBarrier<PIPE_ALL>();
                }

                for (uint32_t i = vecCount; i < curInner; ++i) {
                    outLocal.SetValue(i, FloatToScalar<T>(Finalize(accum.GetValue(i))));
                }
                StoreOutputTile(rowBegin + innerOffset, outLocal, curInner);
            }
        }
    }

    __aicore__ inline void ProcessMiddleContiguousSmallInner(uint64_t begin, uint64_t end)
    {
        AscendC::LocalTensor<T> outLocal = outBuf.Get<T>();
        const bool useWorkspace = tiling->middleSmallWorkspace != 0U;
        uint32_t localCount = 0U;
        const uint64_t beginOuter = begin / tiling->innerElems;
        const uint64_t endOuter = (end + tiling->innerElems - 1U) / tiling->innerElems;
        for (uint64_t outerIdx = beginOuter; outerIdx < endOuter; ++outerIdx) {
            const uint64_t outerBase = outerIdx * tiling->reduceElems * tiling->innerElems;
            const uint64_t outBase = outerIdx * tiling->innerElems;
            const uint64_t rowBegin = outBase;
            const uint64_t rowEnd = rowBegin + tiling->innerElems;
            const uint64_t innerBegin = begin > rowBegin ? (begin - rowBegin) : 0U;
            const uint64_t innerEnd = end < rowEnd ? (end - rowBegin) : tiling->innerElems;
            if (innerBegin >= innerEnd) {
                continue;
            }

            const uint32_t count = static_cast<uint32_t>(innerEnd - innerBegin);
            if (count == 1U) {
                float sum = 0.0f;
                float compensation = 0.0f;
                for (uint64_t reduceIdx = 0U; reduceIdx < tiling->reduceElems; ++reduceIdx) {
                    const uint64_t gmOffset = outerBase + reduceIdx * tiling->innerElems + innerBegin;
                    const float diff =
                        ScalarToFloat(xGm.GetValue(gmOffset)) -
                        ScalarToFloat(meanGm.GetValue(gmOffset));
                    const float value = diff * diff;
                    if constexpr (std::is_same_v<T, bfloat16_t>) {
                        const float corrected = value - compensation;
                        const float next = sum + corrected;
                        compensation = (next - sum) - corrected;
                        sum = next;
                    } else {
                        sum += value;
                    }
                }

                const T value = FloatToScalar<T>(Finalize(sum));
                if (useWorkspace) {
                    outLocal.SetValue(localCount++, value);
                } else {
                    outLocal.SetValue(0U, value);
                    StoreOutputTileScalar(outBase + innerBegin, outLocal, 0U, 1U);
                }
                continue;
            }

            float sums[REDUCE_STD_WITH_MEAN_SMALL_INNER_LIMIT] = {0.0f};
            float compensations[REDUCE_STD_WITH_MEAN_SMALL_INNER_LIMIT] = {0.0f};

            for (uint64_t reduceIdx = 0U; reduceIdx < tiling->reduceElems; ++reduceIdx) {
                const uint64_t gmOffset = outerBase + reduceIdx * tiling->innerElems + innerBegin;
                for (uint32_t localIdx = 0U; localIdx < count; ++localIdx) {
                    const float diff =
                        ScalarToFloat(xGm.GetValue(gmOffset + localIdx)) -
                        ScalarToFloat(meanGm.GetValue(gmOffset + localIdx));
                    const float value = diff * diff;
                    if constexpr (std::is_same_v<T, bfloat16_t>) {
                        const float corrected = value - compensations[localIdx];
                        const float next = sums[localIdx] + corrected;
                        compensations[localIdx] = (next - sums[localIdx]) - corrected;
                        sums[localIdx] = next;
                    } else {
                        sums[localIdx] += value;
                    }
                }
            }

            for (uint32_t localIdx = 0U; localIdx < count; ++localIdx) {
                const T value = FloatToScalar<T>(Finalize(sums[localIdx]));
                if (useWorkspace) {
                    outLocal.SetValue(localCount + localIdx, value);
                } else {
                    outLocal.SetValue(localIdx, value);
                }
            }
            if (useWorkspace) {
                localCount += count;
            } else {
                StoreOutputTileScalar(outBase + innerBegin, outLocal, 0U, count);
            }
        }

        if (useWorkspace) {
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::SyncAll();
            const uint32_t coreNum = tiling->usedCoreNum == 0U ? 1U : tiling->usedCoreNum;
            for (uint32_t phase = 0U; phase < coreNum; ++phase) {
                if (AscendC::GetBlockIdx() == phase && localCount != 0U) {
                    StoreOutputTileScalar(begin, outLocal, 0U, localCount);
                }
                AscendC::SyncAll();
            }
        }
    }

    __aicore__ inline void ProcessGeneric(uint64_t begin, uint64_t end)
    {
        AscendC::LocalTensor<T> outLocal = outBuf.Get<T>();
        const uint32_t outTileElems = GetOutputTileElems();
        uint32_t localCount = 0U;
        uint64_t localOffset = begin;
        for (uint64_t outIdx = begin; outIdx < end; ++outIdx) {
            const uint64_t baseOffset = CalcKeepOffset(outIdx);
            float sum = 0.0f;
            float compensation = 0.0f;
            for (uint64_t reduceIdx = 0; reduceIdx < tiling->reduceElems; ++reduceIdx) {
                const uint64_t offset = baseOffset + CalcReduceOffset(reduceIdx);
                const float xValue = ScalarToFloat(xGm.GetValue(offset));
                const float meanValue = ScalarToFloat(meanGm.GetValue(offset));
                const float diff = xValue - meanValue;
                const float value = diff * diff;
                if constexpr (std::is_same_v<T, bfloat16_t>) {
                    const float corrected = value - compensation;
                    const float next = sum + corrected;
                    compensation = (next - sum) - corrected;
                    sum = next;
                } else {
                    sum += value;
                }
            }
            if (localCount == 0U) {
                localOffset = outIdx;
            }
            outLocal.SetValue(localCount++, FloatToScalar<T>(Finalize(sum)));
            if (localCount == outTileElems) {
                StoreOutputTile(localOffset, outLocal, localCount);
                localCount = 0U;
            }
        }

        if (localCount != 0U) {
            StoreOutputTile(localOffset, outLocal, localCount);
        }
    }

    __aicore__ inline void ProcessGenericTail(uint64_t begin, uint64_t end)
    {
        if (CanProcessGenericTailSmallGrouped()) {
            ProcessGenericTailSmallGrouped(begin, end);
            return;
        }

        AscendC::LocalTensor<T> outLocal = outBuf.Get<T>();
        const uint32_t outTileElems = GetOutputTileElems();
        const uint32_t tailIndex = tiling->reduceCount - 1U;
        const uint64_t innerElems = tiling->reduceShape[tailIndex];
        uint32_t localCount = 0U;
        uint64_t localOffset = begin;

        for (uint64_t outIdx = begin; outIdx < end; ++outIdx) {
            const uint64_t baseOffset = CalcKeepOffset(outIdx);
            float sum = 0.0f;

            if (tailIndex == 0U) {
                uint64_t processed = 0U;
                while (processed < innerElems) {
                    const uint64_t remain = innerElems - processed;
                    const uint32_t cur =
                        remain > tiling->tileElems ? tiling->tileElems : static_cast<uint32_t>(remain);
                    AscendC::LocalTensor<T> xLocal = xBuf.Get<T>();
                    AscendC::LocalTensor<T> meanLocal = meanBuf.Get<T>();
                    LoadLocal(xLocal, xGm, baseOffset + processed, cur);
                    LoadLocal(meanLocal, meanGm, baseOffset + processed, cur);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    sum += ReduceTileSquareSum(xLocal, meanLocal, cur);
                    processed += cur;
                }
            } else {
                uint64_t reduceCoord[REDUCE_STD_WITH_MEAN_MAX_DIMS] = {0};
                uint64_t outerOffset = 0U;
                while (true) {
                    uint64_t processed = 0U;
                    const uint64_t segmentBase = baseOffset + outerOffset;
                    while (processed < innerElems) {
                        const uint64_t remain = innerElems - processed;
                        const uint32_t cur =
                            remain > tiling->tileElems ? tiling->tileElems : static_cast<uint32_t>(remain);
                        AscendC::LocalTensor<T> xLocal = xBuf.Get<T>();
                        AscendC::LocalTensor<T> meanLocal = meanBuf.Get<T>();
                        LoadLocal(xLocal, xGm, segmentBase + processed, cur);
                        LoadLocal(meanLocal, meanGm, segmentBase + processed, cur);
                        AscendC::PipeBarrier<PIPE_ALL>();
                        sum += ReduceTileSquareSum(xLocal, meanLocal, cur);
                        processed += cur;
                    }

                    bool overflow = true;
                    for (uint32_t i = tailIndex; i > 0U; --i) {
                        const uint32_t idx = i - 1U;
                        ++reduceCoord[idx];
                        outerOffset += tiling->reduceStride[idx];
                        if (reduceCoord[idx] < tiling->reduceShape[idx]) {
                            overflow = false;
                            break;
                        }
                        reduceCoord[idx] = 0U;
                        outerOffset -= tiling->reduceShape[idx] * tiling->reduceStride[idx];
                    }
                    if (overflow) {
                        break;
                    }
                }
            }

            if (localCount == 0U) {
                localOffset = outIdx;
            }
            outLocal.SetValue(localCount++, FloatToScalar<T>(Finalize(sum)));
            if (localCount == outTileElems) {
                StoreOutputTile(localOffset, outLocal, localCount);
                localCount = 0U;
            }
        }

        if (localCount != 0U) {
            StoreOutputTile(localOffset, outLocal, localCount);
        }
    }

    __aicore__ inline bool CanProcessGenericTailSmallGrouped() const
    {
        if (tiling->reduceCount <= 1U || tiling->keepCount == 0U) {
            return false;
        }
        const uint32_t tailIndex = tiling->reduceCount - 1U;
        if (tiling->reduceStride[tailIndex] != 1U) {
            return false;
        }
        const uint64_t innerElems = tiling->reduceShape[tailIndex];
        if (innerElems == 0U || innerElems > REDUCE_STD_WITH_MEAN_SMALL_INNER_LIMIT) {
            return false;
        }
        const uint32_t keepTailIndex = tiling->keepCount - 1U;
        return tiling->keepShape[keepTailIndex] <= REDUCE_STD_WITH_MEAN_SMALL_GROUP_LIMIT &&
               tiling->keepStride[keepTailIndex] == innerElems;
    }

    __aicore__ inline void ProcessGenericTailSmallGrouped(uint64_t begin, uint64_t end)
    {
        AscendC::LocalTensor<T> outLocal = outBuf.Get<T>();
        const uint32_t tailIndex = tiling->reduceCount - 1U;
        const uint32_t keepTailIndex = tiling->keepCount - 1U;
        const uint32_t rowElems = static_cast<uint32_t>(tiling->keepShape[keepTailIndex]);
        const uint32_t innerElems = static_cast<uint32_t>(tiling->reduceShape[tailIndex]);
        const uint64_t beginRow = begin / rowElems;
        const uint64_t endRow = (end + rowElems - 1U) / rowElems;

        for (uint64_t rowIdx = beginRow; rowIdx < endRow; ++rowIdx) {
            const uint64_t rowBegin = rowIdx * rowElems;
            const uint64_t rowEnd = rowBegin + rowElems;
            const uint32_t innerBegin = begin > rowBegin ? static_cast<uint32_t>(begin - rowBegin) : 0U;
            const uint32_t innerEnd = end < rowEnd ? static_cast<uint32_t>(end - rowBegin) : rowElems;
            if (innerBegin >= innerEnd) {
                continue;
            }

            const uint32_t count = innerEnd - innerBegin;
            const uint64_t rowBaseOffset = CalcKeepOffset(rowBegin);
            const uint64_t segmentBaseBias = rowBaseOffset + static_cast<uint64_t>(innerBegin) * innerElems;
            const uint32_t segmentElems = count * innerElems;
            float sums[REDUCE_STD_WITH_MEAN_SMALL_GROUP_LIMIT] = {0.0f};
            float compensations[REDUCE_STD_WITH_MEAN_SMALL_GROUP_LIMIT] = {0.0f};
            uint64_t reduceCoord[REDUCE_STD_WITH_MEAN_MAX_DIMS] = {0U};
            uint64_t outerOffset = 0U;

            while (true) {
                const uint64_t segmentBase = segmentBaseBias + outerOffset;
                for (uint32_t linear = 0U; linear < segmentElems; ++linear) {
                    const uint32_t localIdx = linear / innerElems;
                    const float diff =
                        ScalarToFloat(xGm.GetValue(segmentBase + linear)) -
                        ScalarToFloat(meanGm.GetValue(segmentBase + linear));
                    const float value = diff * diff;
                    if constexpr (std::is_same_v<T, bfloat16_t>) {
                        const float corrected = value - compensations[localIdx];
                        const float next = sums[localIdx] + corrected;
                        compensations[localIdx] = (next - sums[localIdx]) - corrected;
                        sums[localIdx] = next;
                    } else {
                        sums[localIdx] += value;
                    }
                }

                bool overflow = true;
                for (uint32_t i = tailIndex; i > 0U; --i) {
                    const uint32_t idx = i - 1U;
                    ++reduceCoord[idx];
                    outerOffset += tiling->reduceStride[idx];
                    if (reduceCoord[idx] < tiling->reduceShape[idx]) {
                        overflow = false;
                        break;
                    }
                    reduceCoord[idx] = 0U;
                    outerOffset -= tiling->reduceShape[idx] * tiling->reduceStride[idx];
                }
                if (overflow) {
                    break;
                }
            }

            for (uint32_t localIdx = 0U; localIdx < count; ++localIdx) {
                outLocal.SetValue(localIdx, FloatToScalar<T>(Finalize(sums[localIdx])));
            }
            StoreOutputTile(rowBegin + innerBegin, outLocal, count);
        }
    }

private:
    const TilingType *tiling = nullptr;
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECIN> xBuf;
    AscendC::TBuf<AscendC::TPosition::VECIN> meanBuf;
    AscendC::TBuf<AscendC::TPosition::VECOUT> outBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> calcBuf0;
    AscendC::TBuf<AscendC::TPosition::VECCALC> calcBuf1;
    AscendC::TBuf<AscendC::TPosition::VECCALC> calcBuf2;
    AscendC::GlobalTensor<T> xGm;
    AscendC::GlobalTensor<T> meanGm;
    AscendC::GlobalTensor<T> yGm;
};
}  // namespace

extern "C" __global__ __aicore__ void reduce_std_with_mean(GM_ADDR x,
                                                           GM_ADDR mean,
                                                           GM_ADDR y,
                                                           GM_ADDR workspace,
                                                           GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
    (void)workspace;
    GET_TILING_DATA(tiling_data, tiling);
    using TilingType = decltype(tiling_data);
    if (tiling_data.dtypeKey == 0U) {
        KernelReduceStdWithMean<float, TilingType> op;
        op.Init(x, mean, y, workspace, tiling_data);
        op.Process();
    } else if (tiling_data.dtypeKey == 1U) {
        KernelReduceStdWithMean<half, TilingType> op;
        op.Init(x, mean, y, workspace, tiling_data);
        op.Process();
    } else {
        KernelReduceStdWithMean<bfloat16_t, TilingType> op;
        op.Init(x, mean, y, workspace, tiling_data);
        op.Process();
    }
}

#ifndef ASCENDC_CPU_DEBUG
void reduce_std_with_mean_do(uint32_t blockDim,
                             void *l2ctrl,
                             void *stream,
                             uint8_t *x,
                             uint8_t *mean,
                             uint8_t *y,
                             uint8_t *workspace,
                             uint8_t *tiling)
{
    reduce_std_with_mean<<<blockDim, l2ctrl, stream>>>(x, mean, y, workspace, tiling);
}
#endif
