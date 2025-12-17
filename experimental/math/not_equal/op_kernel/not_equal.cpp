#include "not_equal.h"

enum class NotEqualTilingKey : uint32_t
{
    TILING_KEY = 0
};

template<uint32_t schMode>
__global__ __aicore__ void not_equal(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(NotEqualTilingData);
    GET_TILING_DATA(tiling_data, tiling);
    if constexpr (schMode == static_cast<uint32_t>(NotEqualTilingKey::TILING_KEY))
        not_equal<DTYPE_X1>(x1, x2, y, tiling_data);
}
