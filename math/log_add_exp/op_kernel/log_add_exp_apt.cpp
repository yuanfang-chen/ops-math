/**
 * \file log_add_exp_arch35.cpp
 * \brief LogAddExp kernel entry (arch35)
 */

#include "arch35/log_add_exp.h"

enum class LogAddExpTilingKey : uint32_t
{
    TILING_KEY_FP32 = 0,
    TILING_KEY_FP16 = 1,
    TILING_KEY_BF16 = 2,
};

template <uint32_t schMode>
__global__ __aicore__ void log_add_exp(GM_ADDR x, GM_ADDR y, GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(LogAddExpTilingData);
    GET_TILING_DATA_WITH_STRUCT(LogAddExpTilingData, tilingData, tiling);
    if constexpr (schMode == static_cast<uint32_t>(LogAddExpTilingKey::TILING_KEY_FP32)) {
        NsLogAddExp::LogAddExp<float, float> op;
        op.Init(x, y, out, &tilingData);
        op.Process();
    }
    if constexpr (schMode == static_cast<uint32_t>(LogAddExpTilingKey::TILING_KEY_FP16)) {
        // Iteration 2: fp16 input, fp32 internal computation
        NsLogAddExp::LogAddExp<half, float> op;
        op.Init(x, y, out, &tilingData);
        op.Process();
    }
    if constexpr (schMode == static_cast<uint32_t>(LogAddExpTilingKey::TILING_KEY_BF16)) {
        // Iteration 2: bf16 input, fp32 internal computation
        NsLogAddExp::LogAddExp<bfloat16_t, float> op;
        op.Init(x, y, out, &tilingData);
        op.Process();
    }
}
