#ifndef REDUCE_ANY_OP_API_H_
#define REDUCE_ANY_OP_API_H_

#include "opdev/op_executor.h"

namespace l0op {
const aclTensor *ReduceAny(const aclTensor *x, const aclIntArray *axes, bool keep_dims, aclOpExecutor *executor);
}

#endif
