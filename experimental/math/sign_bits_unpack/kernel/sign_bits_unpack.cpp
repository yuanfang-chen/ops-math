
#include "kernel_operator.h"
#include "sign_bits_unpack_tiling.h"

using namespace AscendC;

constexpr int32_t BLOCK_SIZE = 256;
constexpr int32_t BUFFER_NUM = 2;

template &lt;typename T&gt;
__aicore__ inline void ComputeUnpack(
    const LocalTensor&lt;uint8_t&gt;&amp; inputUb,
    LocalTensor&lt;T&gt;&amp; outputUb,
    int32_t count)
{
    for (int32_t i = 0; i &lt; count; ++i) {
        uint8_t byte = inputUb[i];
        
        for (int32_t bit = 0; bit &lt; 8; ++bit) {
            uint8_t bitVal = (byte &gt;&gt; bit) &amp; 0x01;
            T val = (bitVal == 0) ? T(1.0f) : T(-1.0f);
            outputUb[i * 8 + bit] = val;
        }
    }
}

extern "C" __global__ __aicore__ void sign_bits_unpack(
    __gm__ uint8_t* inputGm,
    __gm__ void* outputGm,
    __gm__ uint8_t* workspace)
{
    ASSERT(GetBlockIdx() == 0);
    
    __ubuf__ uint8_t inputUbs[BUFFER_NUM][BLOCK_SIZE];
    __ubuf__ float16 outputUbsFp16[BUFFER_NUM][BLOCK_SIZE * 8];
    __ubuf__ float outputUbsFp32[BUFFER_NUM][BLOCK_SIZE * 8];
    
    SignBitsUnpackTilingData tilingData;
    GetTiling(&amp;tilingData, sizeof(SignBitsUnpackTilingData));
    
    int64_t totalLength = tilingData.totalLength;
    int64_t tileDataNum = tilingData.tileDataNum;
    int64_t tileBlockNum = tilingData.tileBlockNum;
    int64_t tilingKey = tilingData.tilingKey;
    
    int64_t tileSizeIn = tileDataNum * sizeof(uint8_t);
    int64_t tileSizeOutFp16 = tileDataNum * 8 * sizeof(float16);
    int64_t tileSizeOutFp32 = tileDataNum * 8 * sizeof(float);
    
    Pipe pipe;
    pipe.InitBuffer(inputUbs[0], sizeof(inputUbs[0]));
    pipe.InitBuffer(inputUbs[1], sizeof(inputUbs[1]));
    
    if (tilingKey == 0) {
        pipe.InitBuffer(outputUbsFp16[0], sizeof(outputUbsFp16[0]));
        pipe.InitBuffer(outputUbsFp16[1], sizeof(outputUbsFp16[1]));
    } else {
        pipe.InitBuffer(outputUbsFp32[0], sizeof(outputUbsFp32[0]));
        pipe.InitBuffer(outputUbsFp32[1], sizeof(outputUbsFp32[1]));
    }
    
    for (int64_t i = 0; i &lt; tileBlockNum + BUFFER_NUM - 1; ++i) {
        int64_t inBufferIdx = i % BUFFER_NUM;
        int64_t computeIdx = i - (BUFFER_NUM - 1);
        
        if (i &lt; tileBlockNum) {
            int64_t currentTile = ((i + 1) * tileDataNum &lt;= totalLength) ? 
                                  tileDataNum : (totalLength - i * tileDataNum);
            
            int64_t currentSizeIn = currentTile * sizeof(uint8_t);
            
            DataCopy(inputUbs[inBufferIdx], inputGm + i * tileDataNum, currentSizeIn);
        }
        
        if (computeIdx &gt;= 0 &amp;&amp; computeIdx &lt; tileBlockNum) {
            int64_t computeBufferIdx = computeIdx % BUFFER_NUM;
            int64_t currentTile = ((computeIdx + 1) * tileDataNum &lt;= totalLength) ? 
                                  tileDataNum : (totalLength - computeIdx * tileDataNum);
            
            if (tilingKey == 0) {
                ComputeUnpack&lt;float16&gt;(inputUbs[computeBufferIdx], 
                                        outputUbsFp16[computeBufferIdx], 
                                        currentTile);
                
                int64_t currentSizeOut = currentTile * 8 * sizeof(float16);
                DataCopy(reinterpret_cast&lt;__gm__ float16*&gt;(outputGm) + computeIdx * tileDataNum * 8, 
                         outputUbsFp16[computeBufferIdx], 
                         currentSizeOut);
            } else {
                ComputeUnpack&lt;float&gt;(inputUbs[computeBufferIdx], 
                                     outputUbsFp32[computeBufferIdx], 
                                     currentTile);
                
                int64_t currentSizeOut = currentTile * 8 * sizeof(float);
                DataCopy(reinterpret_cast&lt;__gm__ float*&gt;(outputGm) + computeIdx * tileDataNum * 8, 
                         outputUbsFp32[computeBufferIdx], 
                         currentSizeOut);
            }
        }
    }
}

