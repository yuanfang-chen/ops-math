#include "reduce_any.h"

#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_log.h"

using namespace op;

namespace l0op {

OP_TYPE_REGISTER(ReduceAny);

const aclTensor *ReduceAny(const aclTensor *x, const aclIntArray *axes, bool keep_dims, aclOpExecutor *executor)
{
    auto *axes_tensor = executor->ConvertToTensor(axes, op::DataType::DT_INT64);
    CHECK_RET(axes_tensor != nullptr, nullptr);

    auto *out = executor->AllocTensor(op::DataType::DT_BOOL, op::Format::FORMAT_ND, op::Format::FORMAT_ND);
    CHECK_RET(out != nullptr, nullptr);

    auto ret = INFER_SHAPE(ReduceAny, OP_INPUT(x, axes_tensor), OP_OUTPUT(out), OP_ATTR(keep_dims));
    if (ret != ACLNN_SUCCESS) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "ReduceAny InferShape failed.");
        return nullptr;
    }

    ret = ADD_TO_LAUNCHER_LIST_AICORE(ReduceAny, OP_INPUT(x, axes_tensor), OP_OUTPUT(out), OP_ATTR(keep_dims));
    OP_CHECK(
        ret == ACLNN_SUCCESS,
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "ReduceAny ADD_TO_LAUNCHER_LIST_AICORE failed."),
        return nullptr);
    return out;
}

}  // namespace l0op
