/**
 * \file log_add_exp_tiling_data.h
 * \brief LogAddExp TilingData structure definition
 */

#ifndef _LOG_ADD_EXP_TILING_DATA_H_
#define _LOG_ADD_EXP_TILING_DATA_H_

struct LogAddExpTilingData {
    int64_t totalLength = 0;    // Total number of output elements (after broadcast)
    int64_t blockFactor = 0;    // Number of elements each core processes
    int64_t ubFactor = 0;       // Number of elements processed per UB iteration
    int64_t needBroadcast = 0;  // Whether broadcast is needed (0=no, 1=yes)
    int64_t dimNum = 0;         // Number of dimensions (used for broadcast)
    int64_t xShape[8] = {0};    // x shape (right-aligned, broadcast dims padded with 1)
    int64_t yShape[8] = {0};    // y shape (right-aligned, broadcast dims padded with 1)
    int64_t outShape[8] = {0};  // Output shape (after broadcast)
    int64_t xStrides[8] = {0};  // x strides (broadcast dim stride=0)
    int64_t yStrides[8] = {0};  // y strides (broadcast dim stride=0)
    int64_t outStrides[8] = {0}; // Output strides
};

#endif
