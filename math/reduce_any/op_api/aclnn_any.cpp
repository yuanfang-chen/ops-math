#include "aclnn_any.h"

extern "C" {

aclnnStatus aclnnReduceAnyGetWorkspaceSize(
    const aclTensor *x,
    const aclIntArray *axes,
    bool keepDims,
    const aclTensor *out,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

aclnnStatus aclnnReduceAny(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);

__attribute__((visibility("default")))
aclnnStatus aclnnAnyGetWorkspaceSize(
    const aclTensor *x,
    const aclIntArray *axes,
    bool keepDims,
    aclTensor *out,
    uint64_t *workspaceSize,
    aclOpExecutor **executor)
{
    return aclnnReduceAnyGetWorkspaceSize(x, axes, keepDims, out, workspaceSize, executor);
}

__attribute__((visibility("default")))
aclnnStatus aclnnAny(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    const aclrtStream stream)
{
    return aclnnReduceAny(workspace, workspaceSize, executor, stream);
}

}
