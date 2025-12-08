#ifndef CALINDEX_UNIFIED_H
#define CALINDEX_UNIFIED_H
#include <cstdint>
constexpr uint32_t kMaxTensorDims = 8;
constexpr uint32_t kMaxIndexPoints = 12; // include 0 and axisLen
__aicore__ inline void ComputeStrides(const uint32_t shape[], uint32_t dim, uint32_t strides[]) {
    if (dim == 0) return;
    strides[dim - 1] = 1;
    for (int32_t i = static_cast<int32_t>(dim) - 2; i >= 0; --i) {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
}
// NOTE: 'unit' must be computed on host as product of all dims except `axis`
// and passed into device CalIndex. This avoids repeated multiplies on device.
// Overload A: sections = 均分个数（必须整除）
// 返回拼接后全局 offset
__aicore__ inline uint32_t CalIndex(const uint32_t srcShape[], uint32_t srcdim,
                                    uint32_t totalNums, int64_t axis_in,
                                    uint32_t sections, uint32_t globalBufferIndex,
                                    uint32_t unit) {
    if (srcdim == 0 || sections == 0) return 0;
    if (globalBufferIndex >= totalNums) return 0;
    // normalize axis
    int64_t a = axis_in;
    if (a < 0) a += static_cast<int64_t>(srcdim);
    uint32_t axis = static_cast<uint32_t>(a);
    if (axis >= srcdim) return 0;
    uint32_t axisLen = srcShape[axis];
    if (axisLen == 0) return 0;
    // ===== 均分：必须整除 =====
    if (axisLen % sections != 0) {
        // 你也可以选择 assert 或 return error
        return 0;
    }
    uint32_t sliceLen = axisLen / sections;
    // compute strides and coords
    uint32_t srcStrides[kMaxTensorDims];
    ComputeStrides(srcShape, srcdim, srcStrides);
    uint32_t coords[kMaxTensorDims];
    uint32_t rem = globalBufferIndex;
    for (uint32_t i = 0; i < srcdim; ++i) {
        coords[i] = (srcStrides[i] == 0) ? 0 : rem / srcStrides[i];
        rem = (srcStrides[i] == 0) ? 0 : rem % srcStrides[i];
    }
    uint32_t srcAxisCoord = coords[axis];
    // ===== 均分 slice 的索引 =====
    uint32_t sliceIdx = srcAxisCoord / sliceLen;
    // 累积长度：sliceIdx * sliceLen
    uint32_t accum = sliceIdx * sliceLen;
    // 转换到局部输出的坐标
    uint32_t outAxisCoord = srcAxisCoord - accum;
    uint32_t outAxisLen = sliceLen;
    // prevTotal along axis = accum * unit
    uint32_t prevTotal = accum * unit;
    // compute inner offset using out shape strides
    uint32_t outShape[kMaxTensorDims];
    uint32_t outStrides[kMaxTensorDims];
    for (uint32_t i = 0; i < srcdim; ++i) {
        outShape[i] = (i == axis) ? outAxisLen : srcShape[i];
    }
    ComputeStrides(outShape, srcdim, outStrides);
    uint32_t innerOffset = 0;
    for (uint32_t i = 0; i < srcdim; ++i) {
        uint32_t c = (i == axis) ? outAxisCoord : coords[i];
        innerOffset += c * outStrides[i];
    }
    return prevTotal + innerOffset;
}
// Overload B: explicit indices list (indices_or_sections array + length)
// indices_or_sections[] contains split points (positions). Host must ensure indices_len <= 10.
__aicore__ inline uint32_t CalIndex(const uint32_t srcShape[], uint32_t srcdim, uint32_t totalNums,
                                    int64_t axis_in, const uint32_t indices_or_sections[], uint32_t indices_len,
                                    uint32_t globalBufferIndex, uint32_t unit) {
    if (srcdim == 0 || indices_len == 0) return 0;
    if (globalBufferIndex >= totalNums) return 0;
    // normalize axis
    int64_t a = axis_in;
    if (a < 0) a += static_cast<int64_t>(srcdim);
    uint32_t axis = static_cast<uint32_t>(a);
    if (axis >= srcdim) return 0;
    uint32_t axisLen = srcShape[axis];
    // build sanitized points array (include 0 and axisLen)
    uint32_t pts[kMaxIndexPoints];
    uint32_t pcount = 0;
    pts[pcount++] = 0;
    // only accept points in (0, axisLen)
    for (uint32_t i = 0; i < indices_len && pcount < kMaxIndexPoints - 1; ++i) {
        uint32_t v = indices_or_sections[i];
        if (v > 0 && v < axisLen) pts[pcount++] = v;
    }
    pts[pcount++] = axisLen;
    // simple insertion sort (small fixed-size)
    for (uint32_t i = 1; i < pcount; ++i) {
        uint32_t key = pts[i];
        int32_t j = static_cast<int32_t>(i) - 1;
        while (j >= 0 && pts[j] > key) { pts[j + 1] = pts[j]; --j; }
        pts[j + 1] = key;
    }
    // dedupe
    uint32_t write = 1;
    for (uint32_t i = 1; i < pcount; ++i) {
        if (pts[i] != pts[write - 1]) pts[write++] = pts[i];
    }
    pcount = write;
    if (pcount < 2) return 0;
    // compute strides & coords
    uint32_t srcStrides[kMaxTensorDims];
    ComputeStrides(srcShape, srcdim, srcStrides);
    uint32_t coords[kMaxTensorDims];
    uint32_t rem = globalBufferIndex;
    for (uint32_t i = 0; i < srcdim; ++i) {
        coords[i] = (srcStrides[i] == 0) ? 0 : rem / srcStrides[i];
        rem = (srcStrides[i] == 0) ? 0 : rem % srcStrides[i];
    }
    uint32_t srcAxisCoord = coords[axis];
    // binary search to find interval [pts[l], pts[l+1])
    uint32_t l = 0, r = pcount - 2; // search indices of interval starts
    uint32_t intervalIdx = pcount - 2;
    while (l <= r) {
        uint32_t mid = (l + r) >> 1;
        uint32_t s = pts[mid];
        uint32_t e = pts[mid + 1];
        if (srcAxisCoord < s) {
            if (mid == 0) { intervalIdx = 0; break; }
            r = mid - 1;
        } else if (srcAxisCoord >= e) {
            l = mid + 1;
        } else {
            intervalIdx = mid;
            break;
        }
        if (l > r) break;
    }
    uint32_t start = pts[intervalIdx];
    uint32_t outAxisLen = pts[intervalIdx + 1] - start;
    uint32_t outAxisCoord = (srcAxisCoord >= start) ? (srcAxisCoord - start) : 0;
    // prev sum of lengths of prior intervals
    uint32_t prevAxisSum = 0;
    for (uint32_t i = 0; i < intervalIdx; ++i) prevAxisSum += (pts[i + 1] - pts[i]);
    uint32_t prevTotal = prevAxisSum * unit;
    // compute inner offset
    uint32_t outShape[kMaxTensorDims];
    uint32_t outStrides[kMaxTensorDims];
    for (uint32_t i = 0; i < srcdim; ++i) outShape[i] = (i == axis) ? outAxisLen : srcShape[i];
    ComputeStrides(outShape, srcdim, outStrides);
    uint32_t innerOffset = 0;
    for (uint32_t i = 0; i < srcdim; ++i) {
        uint32_t c = (i == axis) ? outAxisCoord : coords[i];
        innerOffset += c * outStrides[i];
    }
    return prevTotal + innerOffset;
}
/**
 * @brief 从tensorlist地址获取第index个tensor的实际地址
 * @tparam index：要获取的tensor在tensorlist中的索引
 *         tensorPtr：tensorlist本身的地址
 */
template <typename T>
__aicore__ inline __gm__ T* GetTensorAddr(uint16_t index, GM_ADDR tensorPtr) {
    __gm__ uint64_t* dataAddr = reinterpret_cast<__gm__ uint64_t*>(tensorPtr);
    uint64_t tensorPtrOffset = *dataAddr;
    __gm__ uint64_t* retPtr = dataAddr + (tensorPtrOffset >> 3);
    return reinterpret_cast<__gm__ T*>(*(retPtr + index));
}

template <typename T>
__aicore__ inline void DataCopyPadOutAdaptive(AscendC::GlobalTensor<T> dst, AscendC::LocalTensor<T> src,const uint32_t calCount) {
    const uint64_t totalByte = calCount * sizeof(T);
    uint64_t st =  reinterpret_cast<uint64_t>(src.GetPhyAddr());
    uint64_t en = st + totalByte;
    uint32_t pre = (32 - st % 32) %32;
    uint32_t aft = en % 32;
    uint32_t prenum = pre / sizeof(T);
    uint32_t midnum = (totalByte - pre - aft) /sizeof(T);//对齐的可直接搬运
    
    if(prenum != 0){
        for(int i = 0 ; i < prenum ; i ++){
            dst.SetValue(i,src.GetValue(i));
        }
    }
    if(midnum != 0){
        AscendC::DataCopy(dst[pre / sizeof(T)],src[pre / sizeof(T)],midnum);
    }
    if(aft != 0){
        for(int i = 0 ; i < aft / sizeof(T) ; i ++){
            dst.SetValue(i + midnum +prenum,src.GetValue(i + midnum + prenum));
        }
    }
}


template <typename T>
__aicore__ inline void DataCopyPadInAdaptive(AscendC::LocalTensor<T> dst, AscendC::GlobalTensor<T> src,const uint32_t calCount) {
    const uint64_t totalByte = calCount * sizeof(T);
    uint64_t st =  reinterpret_cast<uint64_t>(src.GetPhyAddr());
    uint64_t en = st + totalByte;
    uint32_t pre = (32 - st % 32) %32;
    uint32_t aft = en % 32;
    uint32_t prenum = pre / sizeof(T);
    uint32_t midnum = (totalByte - pre - aft) /sizeof(T);//对齐的可直接搬运
    if(prenum != 0){
        for(int i = 0 ; i < prenum ; i ++){
            dst.SetValue(i,src.GetValue(i));
        }
    }
    if(midnum != 0){
        AscendC::DataCopy(dst[pre / sizeof(T)],src[pre / sizeof(T)],midnum);
    }
    AscendC::PRINTF("[DEBUG]dst[pre / sizeof(T)] = %d \n",dst.GetPhyAddr(pre / sizeof(T)));
    AscendC::PRINTF("[DEBUG]src[pre / sizeof(T)] = %d \n",reinterpret_cast<uint64_t>(src.GetPhyAddr(pre / sizeof(T))));

    if(aft != 0){
        for(int i = 0 ; i < aft / sizeof(T) ; i ++){
            dst.SetValue(i + midnum +prenum,src.GetValue(i + midnum + prenum));
        }
    }
    AscendC::PRINTF("[DEBUG]End DataCopyPadInAdaptive \n");
}
#endif // CALINDEX_UNIFIED_H
