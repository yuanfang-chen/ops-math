#ifndef REDUCE_ANY_PROTO_H_
#define REDUCE_ANY_PROTO_H_

#include "graph/operator_reg.h"
#include "register/op_impl_registry.h"

namespace ge {

REG_OP(ReduceAny)
    .INPUT(x, ge::TensorType::ALL())
    .INPUT(axes, ge::TensorType::ALL())
    .OUTPUT(y, ge::TensorType::ALL())
    .ATTR(keep_dims, Bool, false)
    .OP_END_FACTORY_REG(ReduceAny);

}  // namespace ge

#endif
