// op_kernel/floor_div_tiling_data.h
#ifndef FLOORDIV_TILING_DATA_H_
#define FLOORDIV_TILING_DATA_H_

#include <cstdint>

struct FloorDivTilingData {
    int64_t totalLength;  // 展平后总元素数
    int32_t alignNum;     // 对齐信息（当前 kernel 未实际使用，可留作扩展）
};

#endif  // FLOORDIV_TILING_DATA_H_
