#ifndef REDUCE_NANSUM_PROTO_H_
#define REDUCE_NANSUM_PROTO_H_
#include "graph/operator_reg.h"
#include "graph/types.h"

namespace ge {
/**
* @brief Computes the sum of elements across dimensions of a tensor,
* treating Not a Numbers(NaNs) as zero .

* @par Inputs:
* Two inputs, including:
* @li x: A Tensor. Must be one of the following types of "T1":
*     float32, float16, bfloat16
* @li axis: A 1D list or tuple of "T2": int32 or int64. Specifies the dimensions to reduce . \n

* @par Attributes:
* keepdims: An optional bool. If "true", retains reduced dimensions with length 1. Defaults to "false" . \n

* @par Outputs:
* y: The reduced tensor. Has the same type and format as input "x" . \n

* @par Third-party framework compatibility
* Compatible with the Pytorch operator ReduceNansum.
*/
REG_OP(ReduceNansum)
    .INPUT(x, "T1")
    .INPUT(axes, "T2")
    .OUTPUT(y, "T1")
    .ATTR(keep_dims, Bool, false)
    .DATATYPE(T1, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .DATATYPE(T2, TensorType::IndexNumberType())
    .OP_END_FACTORY_REG(ReduceNansum)

} // namespace ge
