#include "kernel_operator.h"

using namespace AscendC;

__aicore__ inline void ComputeTile4DScalar(__gm__ const DTYPE_X *x,
                                           __gm__ DTYPE_X *y,
                                           const TileTilingData &td)
{
    // input
    const uint32_t in_n  = td.in_n;
    const uint32_t in_c  = td.in_c;
    const uint32_t in_h  = td.in_h;
    const uint32_t in_w  = td.in_w;

    const uint32_t out_n = td.out_n;
    const uint32_t out_c = td.out_c;
    const uint32_t out_h = td.out_h;
    const uint32_t out_w = td.out_w;

    const uint64_t total = td.totalLength;

    // input stride（NCHW, RowMajor）
    const uint64_t in_stride_w = 1;
    const uint64_t in_stride_h = (uint64_t)in_w;
    const uint64_t in_stride_c = (uint64_t)in_h * in_w;
    const uint64_t in_stride_n = (uint64_t)in_c * in_h * in_w;

    // input stride
    const uint64_t out_stride_w = 1;
    const uint64_t out_stride_h = (uint64_t)out_w;
    const uint64_t out_stride_c = (uint64_t)out_h * out_w;
    const uint64_t out_stride_n = (uint64_t)out_c * out_h * out_w;
    (void)out_stride_w;
    (void)out_stride_h;
    (void)out_stride_c;
    (void)out_stride_n;

    const uint32_t mul_n = td.mul_n;
    const uint32_t mul_c = td.mul_c;
    const uint32_t mul_h = td.mul_h;
    const uint32_t mul_w = td.mul_w;

    int32_t blockIdx = GetBlockIdx();
    int32_t blockNum = GetBlockNum();

    uint64_t blockLen = (total + blockNum - 1) / blockNum;
    uint64_t start    = (uint64_t)blockIdx * blockLen;
    if (start >= total) {
        return;
    }
    uint64_t end = start + blockLen;
    if (end > total) {
        end = total;
    }

    for (uint64_t oidx = start; oidx < end; ++oidx) {
        uint64_t tmp = oidx;

        uint32_t ow = (uint32_t)(tmp % out_w);
        tmp /= out_w;
        uint32_t oh = (uint32_t)(tmp % out_h);
        tmp /= out_h;
        uint32_t oc = (uint32_t)(tmp % out_c);
        tmp /= out_c;
        uint32_t on = (uint32_t)tmp;

        const uint32_t in_n_idx = (in_n > 0U) ? (on % in_n) : 0U;
        const uint32_t in_c_idx = (in_c > 0U) ? (oc % in_c) : 0U;
        const uint32_t in_h_idx = (in_h > 0U) ? (oh % in_h) : 0U;
        const uint32_t in_w_idx = (in_w > 0U) ? (ow % in_w) : 0U;

        const uint64_t iidx =
            (uint64_t)in_n_idx * in_stride_n +
            (uint64_t)in_c_idx * in_stride_c +
            (uint64_t)in_h_idx * in_stride_h +
            (uint64_t)in_w_idx * in_stride_w;

        y[oidx] = x[iidx];
    }
}

// double buffer: mul_n = mul_c = 1, and 4D NCHW
class KernelTileHwUb {
public:
    static constexpr uint32_t BUFFER_NUM = 2;

    __aicore__ inline KernelTileHwUb() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y,
                                const TileTilingData &td)
    {
        in_n  = td.in_n;
        in_c  = td.in_c;
        in_h  = td.in_h;
        in_w  = td.in_w;
        out_n = td.out_n;
        out_c = td.out_c;
        out_h = td.out_h;
        out_w = td.out_w;

        mul_n = td.mul_n;
        mul_c = td.mul_c;
        mul_h = td.mul_h;
        mul_w = td.mul_w;

        // 把 (n, c, h) 展平成“行”（row），每行长度 = in_w
        totalInRows = (uint64_t)in_n * (uint64_t)in_c * (uint64_t)in_h;
        if (totalInRows == 0) {
            rowsBegin   = 0;
            rowsEnd     = 0;
            rowsPerCore = 0;
            return;
        }

        int32_t blockNum = GetBlockNum();
        int32_t blockIdx = GetBlockIdx();

        uint64_t rowsPer = (totalInRows + blockNum - 1) / blockNum;
        rowsBegin        = rowsPer * (uint64_t)blockIdx;
        if (rowsBegin >= totalInRows) {
            rowsBegin   = totalInRows;
            rowsEnd     = totalInRows;
            rowsPerCore = 0;
            return;
        }

        uint64_t end = rowsBegin + rowsPer;
        if (end > totalInRows) {
            end = totalInRows;
        }
        rowsEnd     = end;
        rowsPerCore = (uint32_t)(rowsEnd - rowsBegin);

        if (rowsPerCore == 0) {
            return;
        }

        tileLenIn  = in_w;
        tileLenOut = out_w;

        uint64_t inOffset  = rowsBegin * (uint64_t)in_w;
        uint64_t inLength  = (uint64_t)rowsPerCore * (uint64_t)in_w;

        uint64_t outOffset = rowsBegin * (uint64_t)mul_h * (uint64_t)out_w;
        uint64_t outLength = (uint64_t)rowsPerCore * (uint64_t)mul_h * (uint64_t)out_w;

        xGm.SetGlobalBuffer((__gm__ DTYPE_X*)x + inOffset,  inLength);
        yGm.SetGlobalBuffer((__gm__ DTYPE_X*)y + outOffset, outLength);

        pipe.InitBuffer(inQueue,  BUFFER_NUM, tileLenIn  * sizeof(DTYPE_X));
        pipe.InitBuffer(outQueue, BUFFER_NUM, tileLenOut * sizeof(DTYPE_X));
    }

    __aicore__ inline void Process()
    {
        if (rowsPerCore == 0) {
            return;
        }

        for (uint32_t rowLocal = 0; rowLocal < rowsPerCore; ++rowLocal) {
            CopyIn(rowLocal);
            Compute(rowLocal);
            CopyOut(rowLocal);
        }
    }

private:
    __aicore__ inline void CopyIn(uint32_t rowLocal)
    {
        LocalTensor<DTYPE_X> inLocal = inQueue.AllocTensor<DTYPE_X>();
        DataCopy(inLocal, xGm[rowLocal * tileLenIn], tileLenIn);

        inQueue.EnQue(inLocal);
    }

    __aicore__ inline void Compute(uint32_t /*rowLocal*/)
    {
        LocalTensor<DTYPE_X> inLocal  = inQueue.DeQue<DTYPE_X>();
        LocalTensor<DTYPE_X> outLocal = outQueue.AllocTensor<DTYPE_X>();

        for (uint32_t i = 0; i < tileLenIn; ++i) {
            DTYPE_X v = inLocal.GetValue(i);
            uint32_t base = i * mul_w;
            for (uint32_t mw = 0; mw < mul_w; ++mw) {
                outLocal.SetValue(base + mw, v);
            }
        }

        outQueue.EnQue(outLocal);
        inQueue.FreeTensor(inLocal);
    }

    __aicore__ inline void CopyOut(uint32_t rowLocal)
    {
        LocalTensor<DTYPE_X> outLocal = outQueue.DeQue<DTYPE_X>();

        for (uint32_t kh = 0; kh < mul_h; ++kh) {
            uint64_t rowOffsetOut =
                (uint64_t)(rowLocal * mul_h + kh) * (uint64_t)out_w;
            DataCopy(yGm[rowOffsetOut], outLocal, tileLenOut);
        }

        outQueue.FreeTensor(outLocal);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN,  BUFFER_NUM> inQueue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueue;
    GlobalTensor<DTYPE_X> xGm;
    GlobalTensor<DTYPE_X> yGm;

    uint32_t in_n, in_c, in_h, in_w;
    uint32_t out_n, out_c, out_h, out_w;
    uint32_t mul_n, mul_c, mul_h, mul_w;

    uint64_t totalInRows;   // in_n * in_c * in_h
    uint64_t rowsBegin;
    uint64_t rowsEnd;
    uint32_t rowsPerCore;   // rowsEnd - rowsBegin

    uint32_t tileLenIn;     // = in_w
    uint32_t tileLenOut;    // = out_w = in_w * mul_w
};


extern "C" __global__ __aicore__
void tile_custom(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;

    GET_TILING_DATA(tilingData, tiling);  // TileTilingData

    // 条件满足时走 H/W + UB 优化路径：只在 H/W 方向 Tile
    // const bool hw_only_tile =
    //     (tilingData.mul_n == 1U) &&
    //     (tilingData.mul_c == 1U) &&
    //     (tilingData.out_n == tilingData.in_n) &&
    //     (tilingData.out_c == tilingData.in_c);

    // if (hw_only_tile) {
    //     KernelTileHwUb op;
    //     op.Init(x, y, tilingData);
    //     op.Process();
    // } else {
        // 其他情况走通用 4D 标量路径
    __gm__ const DTYPE_X *xGm = reinterpret_cast<__gm__ const DTYPE_X*>(x);
    __gm__ DTYPE_X       *yGm = reinterpret_cast<__gm__ DTYPE_X*>(y);
    ComputeTile4DScalar(xGm, yGm, tilingData);
    // }
}
