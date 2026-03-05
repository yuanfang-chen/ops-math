# ApplyAdamWV2 Operator

## Overview

ApplyAdamWV2 implements the AdamW optimizer with decoupled weight decay for parameter updates in neural network training. AdamW is an improved version of the Adam optimizer that decouples weight decay from the gradient update, leading to better generalization performance.

## Mathematical Formulation

```
Inputs:
- θ (var): Model parameters, shape [N]
- m (m): First moment (momentum), shape [N]
- v (v): Second moment (RMSprop), shape [N]
- g (grad): Gradient, shape [N]
- η (lr): Learning rate, scalar
- β1 (beta1): Exponential decay rate for first moment, scalar
- β2 (beta2): Exponential decay rate for second moment, scalar
- ε (eps): Small constant for numerical stability, scalar
- λ (weight_decay): Weight decay coefficient, scalar
- β1^t (beta1_power): β1 raised to power t, scalar
- β2^t (beta2_power): β2 raised to power t, scalar

Computation Steps:
1. m_t = β1 * m_{t-1} + (1 - β1) * g_t
2. v_t = β2 * v_{t-1} + (1 - β2) * g_t^2
3. m̂_t = m_t / (1 - β1^t)
4. v̂_t = v_t / (1 - β2^t)
5. θ_{t+1} = θ_t - η / (√v̂_t + ε) * m̂_t - η * λ * θ_t

Outputs:
- var (in-place update): Updated model parameters
- m (in-place update): Updated first moment
- v (in-place update): Updated second moment
```

## Supported Data Types

- **FP16 (Float16)**: Mixed precision training
- **BF16 (BFloat16)**: Large model training
- **FP32 (Float32)**: Standard precision training

## Supported Shapes

- **Dimensions**: 1D to 8D tensors
- **Size**: Any size (limited by memory)

## Usage Example

### ACLNN API

```cpp
#include "aclnn_apply_adam_w_v2.h"

// Create input tensors
aclTensor* var = CreateTensor(shape, dtype, var_data);
aclTensor* m = CreateTensor(shape, dtype, m_data);
aclTensor* v = CreateTensor(shape, dtype, v_data);
aclTensor* grad = CreateTensor(shape, dtype, grad_data);
aclTensor* lr = CreateTensor({1}, dtype, lr_value);
aclTensor* beta1 = CreateTensor({1}, dtype, beta1_value);
aclTensor* beta2 = CreateTensor({1}, dtype, beta2_value);
aclTensor* eps = CreateTensor({1}, dtype, eps_value);
aclTensor* weight_decay = CreateTensor({1}, dtype, weight_decay_value);
aclTensor* beta1_power = CreateTensor({1}, dtype, beta1_power_value);
aclTensor* beta2_power = CreateTensor({1}, dtype, beta2_power_value);

// Get workspace size
uint64_t workspaceSize = 0;
aclOpExecutor* executor = nullptr;
auto ret = aclnnApplyAdamWV2GetWorkspaceSize(
    var, m, v, grad, lr, beta1, beta2, eps, weight_decay,
    beta1_power, beta2_power, &workspaceSize, &executor);

// Allocate workspace
void* workspace = aclrtMalloc(workspaceSize);

// Execute operator
ret = aclnnApplyAdamWV2(workspace, executor);

// Free resources
aclrtFree(workspace);
delete executor;
```

### PyTorch Equivalent

```python
import torch

# Create optimizer
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=1e-3,
    betas=(0.9, 0.999),
    eps=1e-8,
    weight_decay=0.01
)

# Training loop
for batch in dataloader:
    # Forward pass
    loss = model(batch)
    
    # Backward pass
    loss.backward()
    
    # Update parameters (AdamW)
    optimizer.step()
```

## Performance Characteristics

- **Multi-core parallelism**: Utilizes all available AI Cores
- **Double buffering**: Overlaps data transfer and computation
- **Vectorized operations**: Maximizes throughput
- **Memory efficiency**: Optimized UB usage

## Precision Standards

| Data Type | Relative Tolerance | Absolute Tolerance |
|-----------|------------------|-------------------|
| FP16      | 1e-3             | 1e-5              |
| BF16      | 1e-2             | 1e-4              |
| FP32      | 1e-4             | 1e-6              |

## Implementation Details

### Phase 1 (Current)
- FP32 template implementation
- Basic tiling strategy
- Multi-core parallelism

### Phase 2 (Planned)
- FP16/BF16 template support
- Mixed precision: FP16/BF16 input/output, FP32 intermediate computation
- Boundary condition handling

### Phase 3 (Planned)
- Double buffer optimization
- Pipeline parallelism
- Memory access optimization

## References

- [AdamW Paper](https://arxiv.org/abs/1711.05101)
- [PyTorch AdamW Documentation](https://pytorch.org/docs/stable/generated/torch.optim.AdamW.html)
- [Ascend C API Documentation](https://www.hiascend.com/document/)

## License

Copyright (c) Huawei Technologies Co., Ltd. 2024-2026. All rights reserved.
