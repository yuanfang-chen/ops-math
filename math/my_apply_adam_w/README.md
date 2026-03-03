# MyApplyAdamW - Phase 3 Performance Optimized

## Overview
MyApplyAdamW is an optimized implementation of the AdamW optimizer algorithm. This phase-3 optimized version includes several performance enhancements:
1. Enhanced triple-stage pipeline architecture
2. Double buffering mechanisms with optimized memory access patterns 
3. SIMD vectorization optimizations for improved ALU utilization
4. Memory alignment and cache-friendly access patterns
5. Reduced kernel launch overhead

## Algorithm
Implements the AdamW optimizer updates:
```
m_new = beta1 * m + (1 - beta1) * grad
v_new = beta2 * v + (1 - beta2) * grad^2
var_new = var - lr * (m_new / (sqrt(v_new) + epsilon) + weight_decay * var)
```

## Features

### High Performance 
- Triple-stage pipeline design (CopyIn → Compute → CopyOut) to overlap data movement and computation
- Double buffering for efficient memory reuse and reduced stall time
- Vector instructions for optimized arithmetic operations
- Data-type-specific kernels to maximize FLOPs

### High Accuracy
- Mixed-precision internally to preserve accuracy during computations (inputs in fp16/bf16 are promoted to fp32 for calculation)
- Maintains numerical stability through proper ordering of operations

### Scalability
- Efficient multi-core distribution using tiling strategy
- Supports various tensor sizes with different tiling strategies (small/medium/large kernels)

## Interface

### Inputs
- `var`: Model parameters to update, `[N]` shape, supports `fp16`, `fp32`, `bf16`
- `m`: First-order momentum buffer, `[N]` shape, same dtype as `var`
- `v`: Second-order momentum buffer, `[N]` shape, same dtype as `var`
- `grad`: Gradient tensor, `[N]` shape, same dtype as `var`

### Parameters
- `lr`: Learning rate (scalar)
- `beta1`: First-order momentum decay factor (default 0.9)
- `beta2`: Second-order momentum decay factor (default 0.999)
- `epsilon`: Numerical stability parameter (default 1e-8)
- `weight_decay`: Weight decay coefficient (default 0.01)

### Outputs
- `var`: Updated parameters (same dimensions as input)
- `m`: Updated first-order moments (same dimensions as input)
- `v`: Updated second-order moments (same dimensions as input)

Note: Input tensors are updated in-place.

## Performance Optimizations in Phase 3

### 1. Enhanced Pipelined Architecture
Improved triple-stage pipeline in `Process()` implementation with better overlap:
- Stage 1: DataCopy-In operations
- Stage 2: Compute operations
- Stage 3: DataCopy-Out operations

### 2. Advanced Double Buffering
- Dual queue management for optimized pipeline stage overlaps
- Pipeline barriers (`pipe_barrier`) strategically used to eliminate unnecessary synchronization points
- Optimal buffer sizing based on available UB capacity

### 3. Optimized Memory Access Patterns
- Contiguous memory layout for better cache locality
- Improved type conversion performance through macro optimization
- Better bank alignment to avoid memory conflicts

### 4. Specialized Kernels per Datatype
- Separate kernels per datatype and dataset size to enable compiler-level optimization
- Predefined TilingKeys to maximize efficiency for each kernel variant