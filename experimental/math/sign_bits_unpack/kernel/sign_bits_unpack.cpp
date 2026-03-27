#include "kernel_operator.h"
#include "sign_bits_unpack_tiling.h"

using namespace AscendC;

constexpr int32_t VECTORIZE_LEN = 64;
constexpr int32_t BUFFER_NUM = 2;

__constant__ float lookupTable[256][8] = {
    {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f},
    {-1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f},
    {1.0f, -1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f},
    {-1.0f, -1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f},
    {1.0f, 1.0f, -1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f},
    {-1.0f, 1.0f, -1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f},
    {1.0f, -1.0f, -1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f},
    {-1.0f, -1.0f, -1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f},
    {1.0f, 1.0f, 1.0f, -1.0f, 1.0f, 1.0f, 1.0f, 1.0f},
    {-1.0f, 1.0f, 1.0f, -1.0f, 1.0f, 1.0f, 1.0f, 1.0f},
    {1.0f, -1.0f, 1.0f, -1.0f, 1.0f, 1.0f, 1.0f, 1.0f},
    {-1.0f, -1.0f, 1.0f, -1.0f, 1.0f, 1.0f, 1.0f, 1.0f},
    {1.0f, 1.0f, -1.0f, -1.0f, 1.0f, 1.0f, 1.0f, 1.0f},
    {-1.0f, 1.0f, -1.0f, -1.0f, 1.0f, 1.0f, 1.0f, 1.0f},
    {1.0f, -1.0f, -1.0f, -1.0f, 1.0f, 1.0f, 1.0f, 1.0f},
    {-1.0f, -1.0f, -1.0f, -1.0f, 1.0f, 1.0f, 1.0f, 1.0f},
};

template <typename T>
__aicore__ inline void ComputeUnpackWithLookup(
    const LocalTensor<uint8_t>& inputUb,
    LocalTensor<T>& outputUb,
    int32_t count)
{
    for (int32_t i = 0; i < count; ++i) {
        uint8_t byte = inputUb[i];
        
        for (int32_t bit = 0; bit < 8; ++bit) {
            float val = lookupTable[byte][bit];
            outputUb[i * 8 + bit] = T(val);
        }
    }
}

template <typename T>
__aicore__ inline void ComputeUnpackBitwise(
    const LocalTensor<uint8_t>& inputUb,
    LocalTensor<T>& outputUb,
    int32_t count)
{
    for (int32_t i = 0; i < count; ++i) {
        uint8_t byte = inputUb[i];
        
        for (int32_t bit = 0; bit < 8; ++bit) {
            uint8_t bitVal = (byte >> bit) & 0x01;
            T val = (bitVal == 0) ? T(1.0f) : T(-1.0f);
            outputUb[i * 8 + bit] = val;
        }
    }
}

template <typename OutputT>
class SignBitsUnpackKernel {
public:
    __aicore__ static void Process(
        __gm__ uint8_t* inputGm,
        __gm__ OutputT* outputGm,
        const SignBitsUnpackTilingData& tilingData,
        int32_t tileDataNum)
    {
        __ubuf__ uint8_t inputUbs[BUFFER_NUM][VECTORIZE_LEN * 16];
        __ubuf__ OutputT outputUbs[BUFFER_NUM][VECTORIZE_LEN * 16 * 8];
        
        int64_t totalLength = tilingData.totalLength;
        int64_t tileBlockNum = tilingData.tileBlockNum;
        bool hasTail = tilingData.hasTail;
        int64_t tailDataNum = tilingData.tailDataNum;
        
        int64_t tileSizeIn = tileDataNum * sizeof(uint8_t);
        int64_t tileSizeOut = tileDataNum * 8 * sizeof(OutputT);
        
        Pipe pipe;
        pipe.InitBuffer(inputUbs[0], tileSizeIn);
        pipe.InitBuffer(inputUbs[1], tileSizeIn);
        pipe.InitBuffer(outputUbs[0], tileSizeOut);
        pipe.InitBuffer(outputUbs[1], tileSizeOut);
        
        Queue queueIn("queueIn", BUFFER_NUM);
        Queue queueOut("queueOut", BUFFER_NUM);
        
        for (int64_t i = 0; i < tileBlockNum + BUFFER_NUM - 1; ++i) {
            if (i < tileBlockNum) {
                int64_t inBufferIdx = i % BUFFER_NUM;
                int64_t currentTile = tileDataNum;
                
                if (hasTail && i == tileBlockNum - 1) {
                    currentTile = tailDataNum;
                }
                
                int64_t currentSizeIn = currentTile * sizeof(uint8_t);
                DataCopy(inputUbs[inBufferIdx], inputGm + i * tileDataNum, currentSizeIn);
                queueIn.EnQue(inputUbs[inBufferIdx]);
            }
            
            if (i >= BUFFER_NUM - 1 && i < tileBlockNum + BUFFER_NUM - 1) {
                int64_t computeIdx = i - (BUFFER_NUM - 1);
                int64_t computeBufferIdx = computeIdx % BUFFER_NUM;
                int64_t currentTile = tileDataNum;
                
                if (hasTail && computeIdx == tileBlockNum - 1) {
                    currentTile = tailDataNum;
                }
                
                auto currentIn = queueIn.DeQue<LocalTensor<uint8_t>>();
                ComputeUnpackBitwise<OutputT>(currentIn, outputUbs[computeBufferIdx], currentTile);
                queueOut.EnQue(outputUbs[computeBufferIdx]);
            }
            
            if (i >= 2 * (BUFFER_NUM - 1)) {
                int64_t outIdx = i - 2 * (BUFFER_NUM - 1);
                int64_t outBufferIdx = outIdx % BUFFER_NUM;
                int64_t currentTile = tileDataNum;
                
                if (hasTail && outIdx == tileBlockNum - 1) {
                    currentTile = tailDataNum;
                }
                
                int64_t currentSizeOut = currentTile * 8 * sizeof(OutputT);
                auto currentOut = queueOut.DeQue<LocalTensor<OutputT>>();
                DataCopy(outputGm + outIdx * tileDataNum * 8, currentOut, currentSizeOut);
            }
        }
    }
};

extern "C" __global__ __aicore__ void sign_bits_unpack(
    __gm__ uint8_t* inputGm,
    __gm__ void* outputGm,
    __gm__ uint8_t* workspace)
{
    ASSERT(GetBlockIdx() == 0);
    
    SignBitsUnpackTilingData tilingData;
    GetTiling(&tilingData, sizeof(SignBitsUnpackTilingData));
    
    int64_t totalLength = tilingData.totalLength;
    int64_t tileDataNum = tilingData.tileDataNum;
    int64_t tilingKey = tilingData.tilingKey;
    
    if (totalLength == 0) {
        return;
    }
    
    if (tilingKey == static_cast<int64_t>(DtypeTilingKey::kFloat16)) {
        SignBitsUnpackKernel<float16>::Process(
            inputGm, 
            reinterpret_cast<__gm__ float16*>(outputGm), 
            tilingData, 
            static_cast<int32_t>(tileDataNum));
    } else {
        SignBitsUnpackKernel<float>::Process(
            inputGm, 
            reinterpret_cast<__gm__ float*>(outputGm), 
            tilingData, 
            static_cast<int32_t>(tileDataNum));
    }
}
