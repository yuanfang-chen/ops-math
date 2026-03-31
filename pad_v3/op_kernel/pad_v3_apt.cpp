/**
 * @file pad_v3_apt.cpp
 * @brief PadV3 算子 kernel 入口
 *
 * 本文件是 PadV3 算子的 kernel 入口，根据 TilingKey 选择不同的 kernel 模板。
 */

#include "kernel_operator.h"
#include "pad_v3_tilingdata.h"
#include "arch35/pad_simt.h"

namespace ops {
namespace math {
namespace conversion {
namespace pad_v3 {

using namespace AscendC;

// TilingKey 范围定义
constexpr uint64_t SLICE_KEY_START = 10000;
constexpr uint64_t SLICE_KEY_END = 19999;
constexpr uint64_t SIMT_KEY = 20000;
constexpr uint64_t CUT_LAST_DIM_KEY = 30010;
constexpr uint64_t BIG_LAST_DIM_KEY_START = 30021;
constexpr uint64_t BIG_LAST_DIM_KEY_END = 30041;
constexpr uint64_t SMALL_LAST_DIM_KEY_START = 30022;
constexpr uint64_t SMALL_LAST_DIM_KEY_END = 30042;

/**
 * @brief PadV3 kernel 主类
 */
template <typename T>
class PadV3Kernel {
public:
    __aicore__ inline PadV3Kernel() {}
    
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR constant_values, GM_ADDR tilingData) {
        // 获取 TilingData
        mTilingData = reinterpret_cast<PadACTilingData*>(tilingData);
        
        // 初始化输入输出 GM
        mInputGM.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x));
        mOutputGM.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y));
        
        // 获取 constant_values
        if (constant_values != nullptr) {
            mFillValue = *reinterpret_cast<__gm__ T*>(constant_values);
        } else {
            // 默认填充值为 0
            mFillValue = static_cast<T>(0);
        }
    }
    
    __aicore__ inline void Process() {
        uint32_t blockIdx = GetBlockIdx();
        uint32_t blockNum = GetBlockNum();
        
        // 计算 TilingKey（从 TilingData 中获取或根据场景判断）
        // 这里暂时使用 SIMT 模板
        uint64_t tilingKey = SIMT_KEY;
        
        // 根据 TilingKey 选择不同的 kernel 模板
        if (tilingKey == SIMT_KEY) {
            // SIMT 模板
            ProcessSimt(blockIdx, blockNum);
        } else if (tilingKey >= SLICE_KEY_START && tilingKey <= SLICE_KEY_END) {
            // Slice 模板（全负 padding）
            ProcessSlice(blockIdx, blockNum);
        } else if (tilingKey == CUT_LAST_DIM_KEY) {
            // UB 切尾轴模板
            ProcessCutLastDim(blockIdx, blockNum);
        } else if (tilingKey >= BIG_LAST_DIM_KEY_START && tilingKey <= BIG_LAST_DIM_KEY_END) {
            // 尾轴大于 128B 模板
            ProcessBigLastDim(blockIdx, blockNum);
        } else if (tilingKey >= SMALL_LAST_DIM_KEY_START && tilingKey <= SMALL_LAST_DIM_KEY_END) {
            // 尾轴小于等于 128B 模板
            ProcessSmallLastDim(blockIdx, blockNum);
        }
    }

private:
    /**
     * @brief SIMT 模板处理
     */
    __aicore__ inline void ProcessSimt(uint32_t blockIdx, uint32_t blockNum) {
        PadSimt<T> simtKernel;
        simtKernel.Init(reinterpret_cast<GM_ADDR>(mInputGM.GetPhyAddr()),
                        reinterpret_cast<GM_ADDR>(mOutputGM.GetPhyAddr()),
                        reinterpret_cast<GM_ADDR>(mTilingData));
        simtKernel.Process(mFillValue, blockIdx, blockNum);
    }
    
    /**
     * @brief Slice 模板处理（全负 padding）
     */
    __aicore__ inline void ProcessSlice(uint32_t blockIdx, uint32_t blockNum) {
        // TODO: 调用 Slice 的 kernel
        // offsets、sizes 等入参传 nullptr
        // 这里暂时使用 SIMT 模板作为占位
        ProcessSimt(blockIdx, blockNum);
    }
    
    /**
     * @brief UB 切尾轴模板处理
     */
    __aicore__ inline void ProcessCutLastDim(uint32_t blockIdx, uint32_t blockNum) {
        // TODO: 实现 UB 切尾轴的 kernel
        // 暂时使用 SIMT 模板
        ProcessSimt(blockIdx, blockNum);
    }
    
    /**
     * @brief 尾轴大于 128B 模板处理
     */
    __aicore__ inline void ProcessBigLastDim(uint32_t blockIdx, uint32_t blockNum) {
        // TODO: 实现尾轴大于 128B 的 kernel
        // 暂时使用 SIMT 模板
        ProcessSimt(blockIdx, blockNum);
    }
    
    /**
     * @brief 尾轴小于等于 128B 模板处理
     */
    __aicore__ inline void ProcessSmallLastDim(uint32_t blockIdx, uint32_t blockNum) {
        // TODO: 实现尾轴小于等于 128B 的 kernel
        // 暂时使用 SIMT 模板
        ProcessSimt(blockIdx, blockNum);
    }

private:
    GlobalTensor<T> mInputGM;
    GlobalTensor<T> mOutputGM;
    PadACTilingData* mTilingData;
    T mFillValue;
};

// 为每种数据类型定义 kernel 入口
extern "C" __global__ __aicore__ void pad_v3_apt_int8(GM_ADDR x, GM_ADDR paddings, GM_ADDR constant_values,
                                                       GM_ADDR y, GM_ADDR workspace, GM_ADDR tilingData) {
    PadV3Kernel<int8_t> kernel;
    kernel.Init(x, y, constant_values, tilingData);
    kernel.Process();
}

extern "C" __global__ __aicore__ void pad_v3_apt_uint8(GM_ADDR x, GM_ADDR paddings, GM_ADDR constant_values,
                                                        GM_ADDR y, GM_ADDR workspace, GM_ADDR tilingData) {
    PadV3Kernel<uint8_t> kernel;
    kernel.Init(x, y, constant_values, tilingData);
    kernel.Process();
}

extern "C" __global__ __aicore__ void pad_v3_apt_int16(GM_ADDR x, GM_ADDR paddings, GM_ADDR constant_values,
                                                        GM_ADDR y, GM_ADDR workspace, GM_ADDR tilingData) {
    PadV3Kernel<int16_t> kernel;
    kernel.Init(x, y, constant_values, tilingData);
    kernel.Process();
}

extern "C" __global__ __aicore__ void pad_v3_apt_uint16(GM_ADDR x, GM_ADDR paddings, GM_ADDR constant_values,
                                                         GM_ADDR y, GM_ADDR workspace, GM_ADDR tilingData) {
    PadV3Kernel<uint16_t> kernel;
    kernel.Init(x, y, constant_values, tilingData);
    kernel.Process();
}

extern "C" __global__ __aicore__ void pad_v3_apt_int32(GM_ADDR x, GM_ADDR paddings, GM_ADDR constant_values,
                                                        GM_ADDR y, GM_ADDR workspace, GM_ADDR tilingData) {
    PadV3Kernel<int32_t> kernel;
    kernel.Init(x, y, constant_values, tilingData);
    kernel.Process();
}

extern "C" __global__ __aicore__ void pad_v3_apt_uint32(GM_ADDR x, GM_ADDR paddings, GM_ADDR constant_values,
                                                         GM_ADDR y, GM_ADDR workspace, GM_ADDR tilingData) {
    PadV3Kernel<uint32_t> kernel;
    kernel.Init(x, y, constant_values, tilingData);
    kernel.Process();
}

extern "C" __global__ __aicore__ void pad_v3_apt_int64(GM_ADDR x, GM_ADDR paddings, GM_ADDR constant_values,
                                                        GM_ADDR y, GM_ADDR workspace, GM_ADDR tilingData) {
    PadV3Kernel<int64_t> kernel;
    kernel.Init(x, y, constant_values, tilingData);
    kernel.Process();
}

extern "C" __global__ __aicore__ void pad_v3_apt_uint64(GM_ADDR x, GM_ADDR paddings, GM_ADDR constant_values,
                                                         GM_ADDR y, GM_ADDR workspace, GM_ADDR tilingData) {
    PadV3Kernel<uint64_t> kernel;
    kernel.Init(x, y, constant_values, tilingData);
    kernel.Process();
}

extern "C" __global__ __aicore__ void pad_v3_apt_float16(GM_ADDR x, GM_ADDR paddings, GM_ADDR constant_values,
                                                          GM_ADDR y, GM_ADDR workspace, GM_ADDR tilingData) {
    PadV3Kernel<half> kernel;
    kernel.Init(x, y, constant_values, tilingData);
    kernel.Process();
}

extern "C" __global__ __aicore__ void pad_v3_apt_bfloat16(GM_ADDR x, GM_ADDR paddings, GM_ADDR constant_values,
                                                           GM_ADDR y, GM_ADDR workspace, GM_ADDR tilingData) {
    PadV3Kernel<bfloat16_t> kernel;
    kernel.Init(x, y, constant_values, tilingData);
    kernel.Process();
}

extern "C" __global__ __aicore__ void pad_v3_apt_float(GM_ADDR x, GM_ADDR paddings, GM_ADDR constant_values,
                                                        GM_ADDR y, GM_ADDR workspace, GM_ADDR tilingData) {
    PadV3Kernel<float> kernel;
    kernel.Init(x, y, constant_values, tilingData);
    kernel.Process();
}

extern "C" __global__ __aicore__ void pad_v3_apt_double(GM_ADDR x, GM_ADDR paddings, GM_ADDR constant_values,
                                                         GM_ADDR y, GM_ADDR workspace, GM_ADDR tilingData) {
    PadV3Kernel<double> kernel;
    kernel.Init(x, y, constant_values, tilingData);
    kernel.Process();
}

extern "C" __global__ __aicore__ void pad_v3_apt_bool(GM_ADDR x, GM_ADDR paddings, GM_ADDR constant_values,
                                                       GM_ADDR y, GM_ADDR workspace, GM_ADDR tilingData) {
    PadV3Kernel<uint8_t> kernel;  // bool 使用 uint8_t 表示
    kernel.Init(x, y, constant_values, tilingData);
    kernel.Process();
}

}  // namespace pad_v3
}  // namespace conversion
}  // namespace math
}  // namespace ops
