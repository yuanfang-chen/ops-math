/*!
 * \file complex_tiling_data.h
 * \brief Complex operator TilingData structure definition
 */

#ifndef _COMPLEX_TILING_DATA_H_
#define _COMPLEX_TILING_DATA_H_

// Maximum supported dimensions for broadcast
constexpr uint32_t COMPLEX_MAX_DIM = 8;

struct ComplexTilingData {
    // Basic tiling parameters
    int64_t totalLength = 0;     // Total number of elements after broadcast
    int64_t blockFactor = 0;     // Number of elements per AI Core
    int64_t ubFactor = 0;        // Number of elements per UB iteration

    // Broadcast parameters
    uint32_t broadcastMode = 0;  // 0=no broadcast, 1=needs broadcast
    uint32_t dimNum = 0;         // Number of dimensions after broadcast
    uint32_t preloadMode = 1;    // 1=full preload (inputs fit UB), 0=on-demand loading (inputs too large)
    uint32_t reserved0 = 0;      // Padding for alignment
    int64_t realInputSize = 0;   // Actual element count of real input (for UB preload)
    int64_t imagInputSize = 0;   // Actual element count of imag input (for UB preload)

    // Broadcast shape and stride information
    // Used by Kernel to map output linear index back to input indices
    int64_t outShape[COMPLEX_MAX_DIM] = {0};    // Broadcast output shape
    int64_t realStride[COMPLEX_MAX_DIM] = {0};  // real input broadcast stride (0=broadcasted dim)
    int64_t imagStride[COMPLEX_MAX_DIM] = {0};  // imag input broadcast stride (0=broadcasted dim)
};

#endif // _COMPLEX_TILING_DATA_H_
