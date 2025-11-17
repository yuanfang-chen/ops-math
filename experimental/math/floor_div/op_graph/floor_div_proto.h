// math/floor_div/op_graph/floor_div_proto.h
#ifndef OPS_MATH_FLOOR_DIV_PROTO_H_
#define OPS_MATH_FLOOR_DIV_PROTO_H_
#include "graph/operator_reg.h"

namespace ge {
// 先跑通：支持 int32 / float32；任一为 float32 -> 输出 float32，否则 int32
REG_OP(FloorDiv)
  .INPUT(x1, TensorType({DT_INT32, DT_FLOAT}))
  .INPUT(x2, TensorType({DT_INT32, DT_FLOAT}))
  .OUTPUT(y, TensorType({DT_INT32, DT_FLOAT}))
  .OP_END_FACTORY_REG(FloorDiv);
}  // namespace ge
#endif  // OPS_MATH_FLOOR_DIV_PROTO_H_

