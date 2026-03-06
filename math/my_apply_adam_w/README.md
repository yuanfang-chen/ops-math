# MyApplyAdamW Operator

## Overview

MyApplyAdamW implements the AdamW optimizer parameter update algorithm. AdamW is an improved version of the Adam optimizer that decouples weight decay from gradient updates to improve model generalization.

## Mathematical Formulas

The AdamW parameter update formulas:

```
First moment update:
m_t = β1 * m_{t-1} + (1 - β1) * g_t

Second moment update:
v_t = β2 * v_{t-1} + (1 - β2) * g_t^2

Bias correction:
m̂_t = m_t / (1 - β1^t)
v̂_t = v_t / (1 - β2^t)

Parameter update (with decoupled weight decay):
θ_{t+1} = θ_t - η / (√v̂_t + ε) * m̂_t - η * λ * θ_t
```

## Input Parameters

| Parameter | Type | Shape | Description |
|-----------|------|-------|-------------|
| var | aclTensor* | [N] | Model parameters (input and output, in-place) |
| m | aclTensor* | [N] | First moment (input and output, in-place) |
| v | aclTensor* | [N] | Second moment (input and output, in-place) |
| grad | aclTensor* | [N] | Gradient |
| lr | aclTensor* | [1] | Learning rate (scalar) |
| beta1 | aclTensor* | [1] | First moment decay coefficient (scalar) |
| beta2 | aclTensor* | [1] | Second moment decay coefficient (scalar) |
| eps | aclTensor* | [1] | Numerical stability term (scalar) |
| weight_decay | aclTensor* | [1] | Weight decay coefficient (scalar) |
| beta1_power | aclTensor* | [1] | β1^t (scalar) |
| beta2_power | aclTensor* | [1] | β2^t (scalar) |

## Output Parameters

| Parameter | Type | Shape | Description |
|-----------|------|-------|-------------|
| var | aclTensor* | [N] | Updated model parameters (in-place) |
| m | aclTensor* | [N] | Updated first moment (in-place) |
| v | aclTensor* | [N] | Updated second moment (in-place) |

## Supported Data Types

| Data Type | Precision Requirements |
|-----------|----------------------|
| FLOAT16 | rtol=1e-3, atol=1e-5 |
| BFLOAT16 | rtol=1e-2, atol=1e-4 |
| FLOAT32 | rtol=1e-4, atol=1e-6 |

## Supported Shapes

- Dimensions: 1-8
- Each dimension size: 1 to INT_MAX

## API Usage

```cpp
// First stage: Get workspace size
aclnnMyApplyAdamWGetWorkspaceSize(
    var, m, v, grad, lr, beta1, beta2, eps, weight_decay, beta1_power, beta2_power,
    &workspaceSize, &executor);

// Allocate workspace on device
void* workspace = nullptr;
aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_NORMAL_ONLY);

// Second stage: Execute operator
aclnnMyApplyAdamW(workspace, workspaceSize, executor, stream);
```

## Build Instructions

```bash
cd ops-math
bash build.sh --ops=my_apply_adam_w --soc=Ascend910B -j8
```

## References

- [PyTorch AdamW](https://pytorch.org/docs/stable/generated/torch.optim.AdamW.html)
- [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101)
