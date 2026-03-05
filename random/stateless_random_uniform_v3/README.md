# StatelessRandomUniformV3 Operator

## Overview

StatelessRandomUniformV3 is an enhanced version of StatelessRandomUniformV2 that directly generates random numbers in a specified range `[from, to)` without requiring multiple arithmetic operations.

## Key Features

- **Single Operator**: Replaces the chain of operations (StatelessRandomUniformV2 + Muls + Sub + Muls + Sub) with a single efficient operator
- **Range Support**: Directly generates random numbers in the range `[from, to)`
- **Multiple Data Types**: Supports FLOAT, FLOAT16, and BF16
- **Performance**: Optimized for AICore architecture with reduced kernel launch overhead

## Mathematical Transformation

The original implementation (aclnn_random.cpp) uses the following transformation:
```
x = StatelessRandomUniformV2()  # generates [0, 1)
temp = x * from - from
mulToOpOut = x * to
result = mulToOpOut - temp = x * (to - from) + from
```

StatelessRandomUniformV3 directly applies this transformation within the kernel:
```
x = generate_uniform_random()  # generates [0, 1)
result = x * (to - from) + from  # directly produces [from, to)
```

## Usage Example

```cpp
#include "random/stateless_random_uniform_v3/op_host/op_api/stateless_random_uniform_v3.h"

// Parameters
auto self = CreateTensor(shape, DataType::DT_FLOAT);
uint64_t seed = 12345;
uint64_t offset = 0;
int32_t alg = 1;
float from = 10.0f;
float to = 20.0f;

// Execute
auto executor = CREATE_EXECUTOR();
auto result = l0op::StatelessRandomUniformV3(self, seed, offset, alg, from, to, executor.get());
```

## Comparison with Original Implementation

### Original (aclnn_random.cpp)
```cpp
auto uniformOpOut = l0op::StatelessRandomUniformV2(self, seed, offset, alg, executor);
auto mulFromOut = l0op::Muls(uniformOpOut, from, executor);
auto temp = l0op::Sub(mulFromOut, fromTensor, executor);
auto mulToOpOut = l0op::Muls(uniformOpOut, to, executor);
auto computeOut = l0op::Sub(mulToOpOut, temp, executor);
```

### New (StatelessRandomUniformV3)
```cpp
auto computeOut = l0op::StatelessRandomUniformV3(self, seed, offset, alg, from, to, executor);
```

## Benefits

1. **Reduced Kernel Launches**: 5 kernel launches → 1 kernel launch
2. **Lower Memory Footprint**: Fewer intermediate tensors
3. **Better Performance**: Eliminates synchronization between operators
4. **Simpler Code**: Cleaner API usage

## Torch Compatibility

This operator provides the same functionality as PyTorch's `torch.randint` and `torch.rand` with range specification:

```python
# PyTorch
torch.randint(from, to, shape)  # for integers
torch.rand(shape) * (to - from) + from  # for floats
```

```cpp
// CANN
l0op::StatelessRandomUniformV3(tensor, seed, offset, alg, from, to, executor);
```

## Architecture Support

- **Target**: Ascend950 (AIV)
- **Algorithm**: Philox (default)
- **Precision**: FLOAT32, FLOAT16, BF16

## Files Structure

```
stateless_random_uniform_v3/
├── op_host/
│   ├── stateless_random_uniform_v3_def.cpp       # Operator definition
│   ├── stateless_random_uniform_v3_infershape.cpp  # Shape inference
│   ├── arch35/
│   │   └── stateless_random_uniform_v3_tiling_arch35.cpp  # Tiling implementation
│   └── op_api/
│       ├── stateless_random_uniform_v3.h          # API header
│       └── stateless_random_uniform_v3.cpp        # API implementation
├── op_kernel/
│   ├── stateless_random_uniform_v3.cpp           # Kernel entry
│   └── arch35/
│       ├── stateless_random_uniform_v3.h           # Kernel class header
│       └── stateless_random_uniform_v3_impl.h     # Kernel implementation
├── op_graph/
│   └── stateless_random_uniform_v3_graph_infer.cpp  # Graph inference
├── examples/
│   └── arch35/
│       └── test_aclnn_stateless_random_uniform_v3.cpp  # Test example
└── CMakeLists.txt
```
