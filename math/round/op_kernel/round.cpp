#include "kernel_operator.h"
#define GENERAL_OP_IMPL(templateClass, ...)                                     \
    do                                                                          \
    {                                                                           \
        GET_TILING_DATA(tiling_data, tiling);                                   \
        templateClass<__VA_ARGS__> op;                                          \
        op.Init(x, y, tiling_data.smallCoreDataNum, tiling_data.bigCoreDataNum, \
                tiling_data.finalBigTileNum, tiling_data.finalSmallTileNum,     \
                tiling_data.tileDataNum, tiling_data.smallTailDataNum,          \
                tiling_data.bigTailDataNum, tiling_data.tailBlockNum,tiling_data.decimals);\
        op.Process();                                                           \
    } while (0)

constexpr int32_t BUFFER_NUM = 2;

template <typename TYPE_X, typename TYPE_Y, bool IsExistBigCore>

class KernelRound
{
    using T = TYPE_X;

public:
    __aicore__ inline KernelRound() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, uint32_t smallCoreDataNum,
                                uint32_t bigCoreDataNum, uint32_t finalBigTileNum,
                                uint32_t finalSmallTileNum, uint32_t tileDataNum,
                                uint32_t smallTailDataNum, uint32_t bigTailDataNum,
                                uint32_t tailBlockNum,float decimals)
    {
        ASSERT(AscendC::GetBlockNum() != 0 && "block dim can not be zero!");
        uint32_t coreNum = AscendC::GetBlockIdx();
        uint32_t globalBufferIndex = bigCoreDataNum * AscendC::GetBlockIdx();
        this->tileDataNum = tileDataNum;
        this->decimals = decimals;

        // 是否存在大核
        if constexpr (IsExistBigCore)
        {
            if (coreNum < tailBlockNum) // 与大核个数对比，小于，那就在大核里，大于就在小核里
            {
                this->coreDataNum = bigCoreDataNum;
                this->tileNum = finalBigTileNum;
                this->tailDataNum = bigTailDataNum;
            }
            else
            {
                this->coreDataNum = smallCoreDataNum;
                this->tileNum = finalSmallTileNum;
                this->tailDataNum = smallTailDataNum;
                globalBufferIndex -= (bigCoreDataNum - smallCoreDataNum) * (AscendC::GetBlockIdx() - tailBlockNum);
            }
        }
        else
        {
            this->coreDataNum = smallCoreDataNum;
            this->tileNum = finalSmallTileNum;
            this->tailDataNum = smallTailDataNum;
            globalBufferIndex = smallCoreDataNum * AscendC::GetBlockIdx();
        }

        xGm.SetGlobalBuffer((__gm__ TYPE_X *)x + globalBufferIndex, this->coreDataNum);
        yGm.SetGlobalBuffer((__gm__ TYPE_Y *)y + globalBufferIndex, this->coreDataNum);
        pipe.InitBuffer(inQueueX, BUFFER_NUM, this->tileDataNum * sizeof(TYPE_X));
        pipe.InitBuffer(outQueueY, BUFFER_NUM, this->tileDataNum * sizeof(TYPE_Y));
        if constexpr (!std::is_same_v<T, float>)
        {
            pipe.InitBuffer(tmpBuf, this->tileDataNum * sizeof(float)); // 存储格式转换临时变量
        }
        if (decimals !=1){
            pipe.InitBuffer(tmpBuf1, this->tileDataNum * sizeof(float)); // 存储缩放临时变量
        }
        
    }
    __aicore__ inline void Process()
    {
        int32_t loopCount = this->tileNum;
        this->processDataNum = this->tileDataNum;
        for (int32_t i = 0; i < loopCount - 1; i++)
        {
            CopyIn(i);
            Compute(i);
            CopyOut(i);
        }
        this->processDataNum = this->tailDataNum;
        CopyIn(loopCount - 1);
        Compute(loopCount - 1);
        CopyOut(loopCount - 1);
    }

private:
    __aicore__ inline void CopyIn(int32_t progress)
    {
        AscendC::LocalTensor<TYPE_X> xLocal = inQueueX.AllocTensor<TYPE_X>();
        AscendC::DataCopy(xLocal, xGm[progress * this->tileDataNum], this->processDataNum);
        inQueueX.EnQue(xLocal);
    }

    __aicore__ inline void Compute(int32_t progress)
    {
        AscendC::LocalTensor<TYPE_X> xLocal = inQueueX.DeQue<TYPE_X>();
        AscendC::LocalTensor<TYPE_Y> yLocal = outQueueY.AllocTensor<TYPE_Y>();

        if constexpr (std::is_same_v<T, int32_t>){ 
            AscendC::DataCopy(yLocal, xLocal, this->processDataNum);
        }

        else if constexpr (!std::is_same_v<T, float>)
        {
            AscendC::LocalTensor<float> tmp = tmpBuf.Get<float>();
            AscendC::Cast(tmp, xLocal, AscendC::RoundMode::CAST_NONE, this->processDataNum);
            AscendC::printf("decimals is %f\n",decimals);
            if (decimals >1.0f){
                AscendC::LocalTensor<float> tmp1 = tmpBuf1.Get<float>();
                for (int i = 0; i < this->processDataNum; i++) {
                    tmp.SetValue(i, tmp.GetValue(i));
                    AscendC::printf("xLocal[%d]: %f\n", i, tmp.GetValue(i));
                }
                AscendC::Duplicate<float>(tmp1, decimals, this->processDataNum); // 开辟一个向量空间
                AscendC::Mul(tmp, tmp, tmp1, this->processDataNum);
                AscendC::Round(tmp, tmp, this->processDataNum);
                // for (int i = 0; i < this->processDataNum; i++) {
                //     tmp.SetValue(i, tmp.GetValue(i) / decimals);
                //     AscendC::printf("还原后yLocal[%d]: %f\n", i, tmp.GetValue(i));
                // }
                AscendC::Div(tmp, tmp, tmp1, this->processDataNum);
            }
            else{
                AscendC::Round(tmp, tmp, this->processDataNum);
            }
            AscendC::Cast(yLocal, tmp, AscendC::RoundMode::CAST_RINT, this->processDataNum);
            
        }
        else
        {   
            AscendC::printf("float32逻辑分支");
            if(decimals>1.0f){
                AscendC::printf("大于1.0分支");
                AscendC::LocalTensor<float> tmp1 = tmpBuf1.Get<float>(); 
                AscendC::Duplicate<float>(tmp1, decimals, this->processDataNum);
                AscendC::Mul(xLocal, xLocal, tmp1, this->processDataNum);
                AscendC::Round(yLocal, xLocal, this->processDataNum);
                AscendC::Div(yLocal, yLocal, tmp1, this->processDataNum);
            }
            else{
                for (int i = 0; i < this->processDataNum; i++) {
                    AscendC::printf("xLocal[%d]: %f\n", i, xLocal.GetValue(i));
                }

                AscendC::Round(yLocal, xLocal, this->processDataNum);
                for (int i = 0; i < this->processDataNum; i++) {
                    yLocal.SetValue(i, yLocal.GetValue(i));
                    AscendC::printf("yLocal[%d]: %f\n", i, yLocal.GetValue(i));
                }
            }
        }

        outQueueY.EnQue<TYPE_Y>(yLocal);
        inQueueX.FreeTensor(xLocal);
    }

    __aicore__ inline void CopyOut(int32_t progress)
    {
        AscendC::LocalTensor<TYPE_Y> yLocal = outQueueY.DeQue<TYPE_Y>();
        AscendC::DataCopy(yGm[progress * this->tileDataNum], yLocal, this->processDataNum);
        outQueueY.FreeTensor(yLocal);
    }

private:
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> inQueueX;
    AscendC::TQue<AscendC::QuePosition::VECOUT, BUFFER_NUM> outQueueY;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> tmpBuf,tmpBuf1; // tmpBuf用于格式转换临时存储变量，tmpBuf1用于x缩放存储变量
    AscendC::GlobalTensor<TYPE_X> xGm;
    AscendC::GlobalTensor<TYPE_Y> yGm;
    uint32_t coreDataNum;
    uint32_t tileNum;
    uint32_t tileDataNum;
    uint32_t tailDataNum;
    uint32_t processDataNum;
    float decimals;
};

extern "C" __global__ __aicore__ void round(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {

    GENERAL_OP_IMPL(KernelRound, DTYPE_X, DTYPE_Y,true);
}
#ifndef ASCENDC_CPU_DEBUG
void round_do(uint32_t blockDim, void *l2ctrl, void *stream, uint8_t *x, uint8_t *y,
             uint8_t *workspace, uint8_t *tiling)
{
    round<<<blockDim, l2ctrl, stream>>>(x, y, workspace, tiling);
}
#endif