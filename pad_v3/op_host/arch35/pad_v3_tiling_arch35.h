/**
 * @file pad_v3_tiling_arch35.h
 * @brief PadV3 算子 Tiling 实现（arch35）
 *
 * 本文件定义了 PadV3 算子在 arch35 架构下的 Tiling 类和接口。
 */

#ifndef OPS_MATH_CONVERSION_PAD_V3_OP_HOST_ARCH35_PAD_V3_TILING_ARCH35_H_
#define OPS_MATH_CONVERSION_PAD_V3_OP_HOST_ARCH35_PAD_V3_TILING_ARCH35_H_

#include "pad_v3_tilingdata.h"
#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"

namespace ops {
namespace math {
namespace conversion {
namespace pad_v3 {

// TilingKey 定义
// Slice 模板（全负 padding）
constexpr uint64_t PAD_SLICE_KEY_MOVE_ALIGN = 10100;
constexpr uint64_t PAD_SLICE_KEY_MOVE_ALIGN_LAST_DIM = 10101;
constexpr uint64_t PAD_SLICE_KEY_NDDMA = 10102;
constexpr uint64_t PAD_SLICE_KEY_NDDMA_LAST_DIM = 10103;
constexpr uint64_t PAD_SLICE_KEY_MOVE_ALIGN_TWO_DIM = 10150;
constexpr uint64_t PAD_SLICE_KEY_SIMT = 10200;
constexpr uint64_t PAD_SLICE_KEY_MOVE_ALIGN_GATHER = 10300;
constexpr uint64_t PAD_SLICE_KEY_MOVE_UNALIGN_GATHER = 10301;
constexpr uint64_t PAD_SLICE_KEY_TWO_DIM_SMALL_SHAPE = 10400;

// SIMT 模板（混合正负或小 shape）
constexpr uint64_t CONSTANT_SIMT_BRANCH = 20000;

// UB 切尾轴模板
constexpr uint64_t CONSTANT_CUT_LAST_DIM_BRANCH = 30010;

// 尾轴大于 128B 模板
constexpr uint64_t CONSTANT_BIG_LAST_DIM_BRANCH_DIM2 = 30021;
constexpr uint64_t CONSTANT_BIG_LAST_DIM_BRANCH_DIM3 = 30031;
constexpr uint64_t CONSTANT_BIG_LAST_DIM_BRANCH_DIM4 = 30041;

// 尾轴小于等于 128B 模板
constexpr uint64_t CONSTANT_SMALL_LAST_DIM_GATHER_BRANCH_DIM2 = 30022;
constexpr uint64_t CONSTANT_SMALL_LAST_DIM_GATHER_BRANCH_DIM3 = 30032;
constexpr uint64_t CONSTANT_SMALL_LAST_DIM_GATHER_BRANCH_DIM4 = 30042;

/**
 * @brief PadV3 Tiling 类
 *
 * 负责计算 Tiling 参数，选择合适的模板，并填充 TilingData。
 */
class PadACTiling {
 public:
    /**
     * @brief 构造函数
     * @param context Tiling 上下文
     */
    explicit PadACTiling(gert::TilingContext* context);

    /**
     * @brief 执行 Tiling 计算
     * @return 成功返回 ge::GRAPH_SUCCESS，失败返回 ge::GRAPH_FAILED
     */
    ge::graphStatus DoTiling();

 private:
    /**
     * @brief 初始化基础信息
     * @return 成功返回 ge::GRAPH_SUCCESS，失败返回 ge::GRAPH_FAILED
     */
    ge::graphStatus Init();

    /**
     * @brief 获取输入 shape 和属性信息
     * @return 成功返回 ge::GRAPH_SUCCESS，失败返回 ge::GRAPH_FAILED
     */
    ge::graphStatus GetShapeAttrsInfo();

    /**
     * @brief 校验 padding 参数
     * @return 成功返回 ge::GRAPH_SUCCESS，失败返回 ge::GRAPH_FAILED
     */
    ge::graphStatus CheckPaddings();

    /**
     * @brief 合轴处理
     */
    void DimensionCollapse();

    /**
     * @brief Constant 模式的 Tiling 计算
     * @return 成功返回 ge::GRAPH_SUCCESS，失败返回 ge::GRAPH_FAILED
     */
    ge::graphStatus DoTilingModeConstant();

    /**
     * @brief 全正 padding 的 Tiling 计算
     * @return 成功返回 ge::GRAPH_SUCCESS，失败返回 ge::GRAPH_FAILED
     */
    ge::graphStatus DoTilingWithConstant();

    /**
     * @brief 全负 padding 的 Tiling 计算（调用 Slice Tiling）
     * @return 成功返回 ge::GRAPH_SUCCESS，失败返回 ge::GRAPH_FAILED
     */
    ge::graphStatus DoTilingWithSlice();

    /**
     * @brief 计算合轴后的 stride
     */
    void ComputeStride();

    /**
     * @brief 填充 TilingData
     */
    void FillTilingData();

    /**
     * @brief 计算向上对齐
     * @param value 输入值
     * @param align 对齐值
     * @return 对齐后的值
     */
    static uint64_t AlignUp(uint64_t value, uint64_t align) {
        return (value + align - 1) / align * align;
    }

    /**
     * @brief 计算向上取整除法
     * @param a 被除数
     * @param b 除数
     * @return 向上取整的结果
     */
    static uint64_t CeilDiv(uint64_t a, uint64_t b) {
        return (a + b - 1) / b;
    }

    /**
     * @brief 计算两个数的乘积（带溢出检查）
     * @param a 第一个数
     * @param b 第二个数
     * @return 乘积
     */
    static uint64_t MulWithCheck(uint64_t a, uint64_t b) {
        if (a == 0 || b == 0) {
            return 0;
        }
        return a * b;
    }

 private:
    gert::TilingContext* context_;          // Tiling 上下文
    PadACTilingData tilingData_;            // TilingData 数据

    // 输入信息
    std::vector<int64_t> inShape_;          // 原始输入 shape
    std::vector<int64_t> outShape_;         // 原始输出 shape
    std::vector<int64_t> leftPad_;          // 左 padding
    std::vector<int64_t> rightPad_;         // 右 padding
    ge::DataType dataType_;                 // 输入数据类型

    // 合轴后的信息
    std::vector<int64_t> collapsedInShape_;   // 合轴后的输入 shape
    std::vector<int64_t> collapsedOutShape_;  // 合轴后的输出 shape
    std::vector<int64_t> collapsedLeftPad_;   // 合轴后的左 padding

    // 标志位
    bool isPadAllPositive_;                 // padding 是否全为正
    bool isPadAllNegative_;                 // padding 是否全为负
    bool paddingsContiguous_;               // paddings 是否为 contiguous 格式
    std::string mode_;                      // padding 模式

    // 硬件信息
    uint64_t ubSize_;                       // UB 大小
    uint64_t blockSize_;                    // Block 大小（32B）
    uint64_t vectorSize_;                   // Vector 大小（256B）
    uint64_t vectorCoreNum_;                // Vector 核数

    // Tiling 参数
    uint64_t tilingKey_;                    // TilingKey
    uint64_t outShapeSize_;                 // 输出 shape 总元素数
};

}  // namespace pad_v3
}  // namespace conversion
}  // namespace math
}  // namespace ops

#endif  // OPS_MATH_CONVERSION_PAD_V3_OP_HOST_ARCH35_PAD_V3_TILING_ARCH35_H_
