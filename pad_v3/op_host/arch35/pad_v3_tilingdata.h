/**
 * @file pad_v3_tilingdata.h
 * @brief PadV3 TilingData 结构体定义
 *
 * 本文件定义了 PadV3 算子的 TilingData 结构体，用于在 Host 和 Kernel 之间传递 Tiling 参数。
 */

#ifndef OPS_MATH_CONVERSION_PAD_V3_OP_HOST_ARCH35_PAD_V3_TILINGDATA_H_
#define OPS_MATH_CONVERSION_PAD_V3_OP_HOST_ARCH35_PAD_V3_TILINGDATA_H_

#include <cstdint>

namespace ops {
namespace math {
namespace conversion {
namespace pad_v3 {

// 最大支持的维度数
constexpr uint64_t PAD_MAX_DIMS_NUM = 8;

/**
 * @brief PadV3 算子的 TilingData 结构体
 *
 * 用于存储合轴后的输入输出 shape、padding 信息以及 UB 切分参数。
 */
struct PadACTilingData {
    uint8_t dimNum;                   // 合轴后的维度大小
    uint8_t ubAxis;                   // UB 切分轴的下标，从 0 开始
    uint32_t ubFactor;                // UB 切分轴的切分因子
    uint32_t ubTotalCount;            // UB 切分轴切分后剩余的大小，与高维的乘积
    uint32_t ubPerCoreCount;          // ceildiv(ubTotalCount, usedCoreNum)
    uint32_t outTileSize;             // UB 切分块的大小
    uint32_t additionTileSize;        // 需要的额外 UB 空间大小
    uint64_t inShape[PAD_MAX_DIMS_NUM];   // 合轴后的 input shape 大小
    uint64_t outShape[PAD_MAX_DIMS_NUM];  // 合轴后的 output shape 大小
    uint64_t inStride[PAD_MAX_DIMS_NUM];  // 合轴后的 input shape 对应的 stride 大小
    uint64_t outStride[PAD_MAX_DIMS_NUM]; // 合轴后的 output shape 对应的 stride 大小
    int64_t leftPad[PAD_MAX_DIMS_NUM];    // 合轴后的每一维度上的 leftPad 大小
};

}  // namespace pad_v3
}  // namespace conversion
}  // namespace math
}  // namespace ops

#endif  // OPS_MATH_CONVERSION_PAD_V3_OP_HOST_ARCH35_PAD_V3_TILINGDATA_H_
