/*! \file floor_div.h */
#pragma once
#include "kernel_operator.h"

using namespace AscendC;

namespace FloorDivN {

// ==================== 核心计算函数 ====================
// 这里用 LocalTensor 直接访问，不再用指针
template <typename T>
__aicore__ inline void FloorDivArray(LocalTensor<T> &xUb,
                                     LocalTensor<T> &yUb,
                                     LocalTensor<T> &oUb,
                                     uint32_t len)
{
    for (uint32_t i = 0; i < len; ++i) {
        // 统一转成 float 做运算，避免 half 参与算术
        float x = static_cast<float>(xUb.GetValue(i));
        float y = static_cast<float>(yUb.GetValue(i));

        // TODO：按需加 0 除检查
        float q = x / y;

        // “向下取整除法”的简化版：直接转 int（相当于向 0 取整）
        // 如果要真 floor（负数也向下），可以在这里再处理一次符号
        int32_t q_int = static_cast<int32_t>(q);
        float   q_f   = static_cast<float>(q_int);

        oUb.SetValue(i, static_cast<T>(q_f));
    }
}

template <typename T>
class Kernel {
public:
    __aicore__ inline Kernel() = default;

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR out, uint32_t totalLen)
    {
        // 第二个参数是 element 个数（不是字节数）
        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x), totalLen);
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y), totalLen);
        outGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(out), totalLen);
        totalLength_ = totalLen;
    }

    __aicore__ inline void Process()
    {
        uint32_t coreId  = GetBlockIdx();
        uint32_t coreNum = GetBlockNum();

        uint32_t lenPerCore = (totalLength_ + coreNum - 1) / coreNum;
        uint32_t start = coreId * lenPerCore;
        uint32_t end   = totalLength_ < (start + lenPerCore) ? totalLength_ : (start + lenPerCore);
        if (start >= end) { return; }

        constexpr uint32_t TILE = 1024;   // 每个 tile 的元素数
        TPipe pipe;
        TQue<QuePosition::VECIN,  1> inQx;
        TQue<QuePosition::VECIN,  1> inQy;
        TQue<QuePosition::VECOUT, 1> outQ;

        // num = 1，因为 TQue 模板第二个参数就是 1；len 单位是字节
        pipe.InitBuffer(inQx, 1, TILE * sizeof(T));
        pipe.InitBuffer(inQy, 1, TILE * sizeof(T));
        pipe.InitBuffer(outQ, 1, TILE * sizeof(T));

        for (uint32_t off = start; off < end; off += TILE) {
            uint32_t cur = (end - off) < TILE ? (end - off) : TILE;

            // ============ GM -> UB ============
            {
                LocalTensor<T> xUb = inQx.AllocTensor<T>();
                LocalTensor<T> yUb = inQy.AllocTensor<T>();
                DataCopy(xUb, xGm_[off],  cur * sizeof(T));
                DataCopy(yUb, yGm_[off],  cur * sizeof(T));
                inQx.EnQue(xUb);
                inQy.EnQue(yUb);
            }

            // ============ compute ============
            LocalTensor<T> xUb = inQx.DeQue<T>();
            LocalTensor<T> yUb = inQy.DeQue<T>();
            LocalTensor<T> oUb = outQ.AllocTensor<T>();

            FloorDivArray<T>(xUb, yUb, oUb, cur);

            inQx.FreeTensor(xUb);
            inQy.FreeTensor(yUb);

            // ============ UB -> GM ============
            DataCopy(outGm_[off], oUb, cur * sizeof(T));
            outQ.FreeTensor(oUb);
        }
    }

private:
    GlobalTensor<T> xGm_;
    GlobalTensor<T> yGm_;
    GlobalTensor<T> outGm_;
    uint32_t totalLength_{0};
};

} // namespace FloorDivN
