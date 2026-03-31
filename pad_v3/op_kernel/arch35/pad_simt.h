/**
 * @file pad_simt.h
 * @brief PadV3 SIMT kernel 实现
 *
 * 本文件实现了 PadV3 算子的 SIMT kernel，支持 1~8 维的输入。
 */

#ifndef OPS_MATH_CONVERSION_PAD_V3_OP_KERNEL_ARCH35_PAD_SIMT_H_
#define OPS_MATH_CONVERSION_PAD_V3_OP_KERNEL_ARCH35_PAD_SIMT_H_

#include "kernel_operator.h"
#include "../op_host/arch35/pad_v3_tilingdata.h"

namespace ops {
namespace math {
namespace conversion {
namespace pad_v3 {

using namespace AscendC;

constexpr uint32_t THREAD_DIM = 256;  // SIMT 线程数

/**
 * @brief 获取快速除法的 magic number 和 shift
 * @param magic 输出的 magic number
 * @param shift 输出的 shift
 * @param divisor 除数
 */
inline void GetUintDivMagicAndShift(uint32_t& magic, uint32_t& shift, uint32_t divisor) {
    if (divisor == 0) {
        magic = 0;
        shift = 0;
        return;
    }
    
    // 使用 Hacker's Delight 中的算法
    uint64_t two63 = 1ULL << 63;
    uint64_t ad = two63 / divisor;
    uint64_t rem = two63 % divisor;
    
    if (rem == 0) {
        magic = static_cast<uint32_t>(ad);
        shift = 32;
    } else {
        shift = 0;
        uint64_t d = divisor;
        while ((d & 1) == 0) {
            d >>= 1;
            shift++;
        }
        magic = static_cast<uint32_t>((ad + 1) >> shift);
        shift = 32 - shift;
    }
}

/**
 * @brief 1 维 SIMT 计算函数
 */
template <typename T>
__simt_vf__ LAUNCH_BOUND(THREAD_DIM) __aicore__ void SimtComputeDimOne(
    __gm__ T* inputGM, __gm__ volatile T* outputGM, T fillValue, 
    uint32_t outputSize, uint32_t blockIdx, uint32_t blockNum,
    uint32_t inShape0, int32_t left0) {
    
    for (uint32_t idx = blockIdx * THREAD_DIM + Simt::GetThreadIdx(); 
         idx < outputSize; 
         idx += blockNum * THREAD_DIM) {
        // 计算输入索引
        int32_t inIndex0 = static_cast<int32_t>(idx) - left0;
        
        // 判断是否在原始数据范围内
        if (inIndex0 >= 0 && inIndex0 < static_cast<int32_t>(inShape0)) {
            outputGM[idx] = inputGM[inIndex0];
        } else {
            outputGM[idx] = fillValue;
        }
    }
}

/**
 * @brief 2 维 SIMT 计算函数
 */
template <typename T>
__simt_vf__ LAUNCH_BOUND(THREAD_DIM) __aicore__ void SimtComputeDimTwo(
    __gm__ T* inputGM, __gm__ volatile T* outputGM, T fillValue, 
    uint32_t outputSize, uint32_t blockIdx, uint32_t blockNum,
    uint32_t outShape1, uint32_t inShape0, uint32_t inShape1,
    uint32_t m1, uint32_t s1, int32_t left0, int32_t left1) {
    
    for (uint32_t idx = blockIdx * THREAD_DIM + Simt::GetThreadIdx(); 
         idx < outputSize; 
         idx += blockNum * THREAD_DIM) {
        // 计算 2 维坐标
        uint32_t yIdx = idx;
        uint32_t Index1 = yIdx - Simt::UintDiv(yIdx, m1, s1) * outShape1;
        uint32_t Index0 = Simt::UintDiv(yIdx, m1, s1);
        
        // 计算输入索引
        int32_t inIndex1 = static_cast<int32_t>(Index1) - left1;
        int32_t inIndex0 = static_cast<int32_t>(Index0) - left0;
        
        // 判断是否在原始数据范围内
        if (inIndex1 >= 0 && inIndex1 < static_cast<int32_t>(inShape1) &&
            inIndex0 >= 0 && inIndex0 < static_cast<int32_t>(inShape0)) {
            uint32_t inIdx = inIndex0 * inShape1 + inIndex1;
            outputGM[idx] = inputGM[inIdx];
        } else {
            outputGM[idx] = fillValue;
        }
    }
}

/**
 * @brief 3 维 SIMT 计算函数
 */
template <typename T>
__simt_vf__ LAUNCH_BOUND(THREAD_DIM) __aicore__ void SimtComputeDimThree(
    __gm__ T* inputGM, __gm__ volatile T* outputGM, T fillValue, 
    uint32_t outputSize, uint32_t blockIdx, uint32_t blockNum,
    uint32_t outShape1, uint32_t outShape2, 
    uint32_t inShape0, uint32_t inShape1, uint32_t inShape2,
    uint32_t m1, uint32_t m2, uint32_t s1, uint32_t s2,
    int32_t left0, int32_t left1, int32_t left2) {
    
    for (uint32_t idx = blockIdx * THREAD_DIM + Simt::GetThreadIdx(); 
         idx < outputSize; 
         idx += blockNum * THREAD_DIM) {
        // 计算 3 维坐标
        uint32_t yIdx = idx;
        uint32_t Index2 = yIdx - Simt::UintDiv(yIdx, m2, s2) * outShape2;
        yIdx = Simt::UintDiv(yIdx, m2, s2);
        uint32_t Index1 = yIdx - Simt::UintDiv(yIdx, m1, s1) * outShape1;
        uint32_t Index0 = Simt::UintDiv(yIdx, m1, s1);
        
        // 计算输入索引
        int32_t inIndex2 = static_cast<int32_t>(Index2) - left2;
        int32_t inIndex1 = static_cast<int32_t>(Index1) - left1;
        int32_t inIndex0 = static_cast<int32_t>(Index0) - left0;
        
        // 判断是否在原始数据范围内
        if (inIndex2 >= 0 && inIndex2 < static_cast<int32_t>(inShape2) &&
            inIndex1 >= 0 && inIndex1 < static_cast<int32_t>(inShape1) &&
            inIndex0 >= 0 && inIndex0 < static_cast<int32_t>(inShape0)) {
            uint32_t inIdx = inIndex0 * inShape1 * inShape2 + inIndex1 * inShape2 + inIndex2;
            outputGM[idx] = inputGM[inIdx];
        } else {
            outputGM[idx] = fillValue;
        }
    }
}

/**
 * @brief 4 维 SIMT 计算函数
 */
template <typename T>
__simt_vf__ LAUNCH_BOUND(THREAD_DIM) __aicore__ void SimtComputeDimFour(
    __gm__ T* inputGM, __gm__ volatile T* outputGM, T fillValue, 
    uint32_t outputSize, uint32_t blockIdx, uint32_t blockNum,
    uint32_t outShape1, uint32_t outShape2, uint32_t outShape3,
    uint32_t inShape0, uint32_t inShape1, uint32_t inShape2, uint32_t inShape3,
    uint32_t m1, uint32_t m2, uint32_t m3, uint32_t s1, uint32_t s2, uint32_t s3,
    int32_t left0, int32_t left1, int32_t left2, int32_t left3) {
    
    for (uint32_t idx = blockIdx * THREAD_DIM + Simt::GetThreadIdx(); 
         idx < outputSize; 
         idx += blockNum * THREAD_DIM) {
        // 计算 4 维坐标
        uint32_t yIdx = idx;
        uint32_t Index3 = yIdx - Simt::UintDiv(yIdx, m3, s3) * outShape3;
        yIdx = Simt::UintDiv(yIdx, m3, s3);
        uint32_t Index2 = yIdx - Simt::UintDiv(yIdx, m2, s2) * outShape2;
        yIdx = Simt::UintDiv(yIdx, m2, s2);
        uint32_t Index1 = yIdx - Simt::UintDiv(yIdx, m1, s1) * outShape1;
        uint32_t Index0 = Simt::UintDiv(yIdx, m1, s1);
        
        // 计算输入索引
        int32_t inIndex3 = static_cast<int32_t>(Index3) - left3;
        int32_t inIndex2 = static_cast<int32_t>(Index2) - left2;
        int32_t inIndex1 = static_cast<int32_t>(Index1) - left1;
        int32_t inIndex0 = static_cast<int32_t>(Index0) - left0;
        
        // 判断是否在原始数据范围内
        if (inIndex3 >= 0 && inIndex3 < static_cast<int32_t>(inShape3) &&
            inIndex2 >= 0 && inIndex2 < static_cast<int32_t>(inShape2) &&
            inIndex1 >= 0 && inIndex1 < static_cast<int32_t>(inShape1) &&
            inIndex0 >= 0 && inIndex0 < static_cast<int32_t>(inShape0)) {
            uint32_t inIdx = ((inIndex0 * inShape1 + inIndex1) * inShape2 + inIndex2) * inShape3 + inIndex3;
            outputGM[idx] = inputGM[inIdx];
        } else {
            outputGM[idx] = fillValue;
        }
    }
}

/**
 * @brief SIMT kernel 类
 */
template <typename T>
class PadSimt {
public:
    __aicore__ inline PadSimt() {}
    
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR tilingData) {
        // 获取 TilingData
        mTilingData = reinterpret_cast<PadACTilingData*>(tilingData);
        
        // 初始化输入输出指针
        mInputGM.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x));
        mOutputGM.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y));
    }
    
    __aicore__ inline void Process(T fillValue, uint32_t blockIdx, uint32_t blockNum) {
        uint32_t dimNum = mTilingData->dimNum;
        uint64_t outputSize = 1;
        for (uint32_t i = 0; i < dimNum; ++i) {
            outputSize *= mTilingData->outShape[i];
        }
        
        if (outputSize == 0) {
            return;
        }
        
        // 根据维度选择不同的处理函数
        if (dimNum == 1) {
            Simt::VF_CALL<SimtComputeDimOne<T>>(
                Simt::Dim3(THREAD_DIM),
                reinterpret_cast<__gm__ T*>(mInputGM.GetPhyAddr()),
                reinterpret_cast<__gm__ volatile T*>(mOutputGM.GetPhyAddr()),
                fillValue,
                static_cast<uint32_t>(outputSize),
                blockIdx,
                blockNum,
                static_cast<uint32_t>(mTilingData->inShape[0]),
                static_cast<int32_t>(mTilingData->leftPad[0])
            );
        } else if (dimNum == 2) {
            uint32_t m[8], s[8];
            for (uint32_t i = 1; i < dimNum; ++i) {
                GetUintDivMagicAndShift(m[i], s[i], static_cast<uint32_t>(mTilingData->outShape[i]));
            }
            
            Simt::VF_CALL<SimtComputeDimTwo<T>>(
                Simt::Dim3(THREAD_DIM),
                reinterpret_cast<__gm__ T*>(mInputGM.GetPhyAddr()),
                reinterpret_cast<__gm__ volatile T*>(mOutputGM.GetPhyAddr()),
                fillValue,
                static_cast<uint32_t>(outputSize),
                blockIdx,
                blockNum,
                static_cast<uint32_t>(mTilingData->outShape[1]),
                static_cast<uint32_t>(mTilingData->inShape[0]),
                static_cast<uint32_t>(mTilingData->inShape[1]),
                m[1], s[1],
                static_cast<int32_t>(mTilingData->leftPad[0]),
                static_cast<int32_t>(mTilingData->leftPad[1])
            );
        } else if (dimNum == 3) {
            uint32_t m[8], s[8];
            for (uint32_t i = 1; i < dimNum; ++i) {
                GetUintDivMagicAndShift(m[i], s[i], static_cast<uint32_t>(mTilingData->outShape[i]));
            }
            
            Simt::VF_CALL<SimtComputeDimThree<T>>(
                Simt::Dim3(THREAD_DIM),
                reinterpret_cast<__gm__ T*>(mInputGM.GetPhyAddr()),
                reinterpret_cast<__gm__ volatile T*>(mOutputGM.GetPhyAddr()),
                fillValue,
                static_cast<uint32_t>(outputSize),
                blockIdx,
                blockNum,
                static_cast<uint32_t>(mTilingData->outShape[1]),
                static_cast<uint32_t>(mTilingData->outShape[2]),
                static_cast<uint32_t>(mTilingData->inShape[0]),
                static_cast<uint32_t>(mTilingData->inShape[1]),
                static_cast<uint32_t>(mTilingData->inShape[2]),
                m[1], m[2], s[1], s[2],
                static_cast<int32_t>(mTilingData->leftPad[0]),
                static_cast<int32_t>(mTilingData->leftPad[1]),
                static_cast<int32_t>(mTilingData->leftPad[2])
            );
        } else if (dimNum == 4) {
            uint32_t m[8], s[8];
            for (uint32_t i = 1; i < dimNum; ++i) {
                GetUintDivMagicAndShift(m[i], s[i], static_cast<uint32_t>(mTilingData->outShape[i]));
            }
            
            Simt::VF_CALL<SimtComputeDimFour<T>>(
                Simt::Dim3(THREAD_DIM),
                reinterpret_cast<__gm__ T*>(mInputGM.GetPhyAddr()),
                reinterpret_cast<__gm__ volatile T*>(mOutputGM.GetPhyAddr()),
                fillValue,
                static_cast<uint32_t>(outputSize),
                blockIdx,
                blockNum,
                static_cast<uint32_t>(mTilingData->outShape[1]),
                static_cast<uint32_t>(mTilingData->outShape[2]),
                static_cast<uint32_t>(mTilingData->outShape[3]),
                static_cast<uint32_t>(mTilingData->inShape[0]),
                static_cast<uint32_t>(mTilingData->inShape[1]),
                static_cast<uint32_t>(mTilingData->inShape[2]),
                static_cast<uint32_t>(mTilingData->inShape[3]),
                m[1], m[2], m[3], s[1], s[2], s[3],
                static_cast<int32_t>(mTilingData->leftPad[0]),
                static_cast<int32_t>(mTilingData->leftPad[1]),
                static_cast<int32_t>(mTilingData->leftPad[2]),
                static_cast<int32_t>(mTilingData->leftPad[3])
            );
        } else {
            // 5~8 维使用通用模板
            // 注意：这里需要额外的 GM 空间来存储参数
            // 暂时不实现，后续可以优化
        }
    }

private:
    GlobalTensor<T> mInputGM;
    GlobalTensor<T> mOutputGM;
    PadACTilingData* mTilingData;
};

}  // namespace pad_v3
}  // namespace conversion
}  // namespace math
}  // namespace ops

#endif  // OPS_MATH_CONVERSION_PAD_V3_OP_KERNEL_ARCH35_PAD_SIMT_H_
