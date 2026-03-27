/*!
 * \file complex_arch35.cpp
 * \brief Complex operator kernel entry (arch35)
 *
 * Template parameters (matching complex_tiling_key.h ASCENDC_TPL_ARGS_DECL):
 *   - D_T: Data type, mapped from ASCENDC_TPL_DATATYPE_DECL
 *   - BROADCAST_MODE: Broadcast mode (0=no broadcast, 1=broadcast), from ASCENDC_TPL_UINT_DECL
 */

#include "arch35/complex.h"

template <typename D_T, int BROADCAST_MODE>
__global__ __aicore__ void complex(GM_ADDR real, GM_ADDR imag, GM_ADDR out,
                                   GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(ComplexTilingData);
    GET_TILING_DATA_WITH_STRUCT(ComplexTilingData, tilingData, tiling);

    NsComplex::Complex<D_T, BROADCAST_MODE> op;
    op.Init(real, imag, out, &tilingData);
    op.Process();
}
