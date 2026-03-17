# StatelessRandomUniformV3 Operator

## Overview

StatelessRandomUniformV3 is an enhanced version of StatelessRandomUniformV2 that directly generates random numbers in a specified range `[from, to)` without requiring multiple arithmetic operations.

V3 internalizes two different chain-call paths from the upper-layer ACLNN APIs via the attribute `uniformV3ScaleMode`:
- **Uniform mode** (`uniformV3ScaleMode=0`): Replaces `V2 + Muls + Add` (3-operator chain from `aclnnInplaceUniform`, float range)
- **Random mode** (`uniformV3ScaleMode=1`): Replaces `V2 + Muls + Sub + Muls + Sub` (5-operator chain from `aclnnInplaceRandom`, integer range)

## Key Features

- **Single Operator**: Replaces 3 or 5 chained operators with a single fused kernel
- **Range Support**: Directly generates random numbers in the range `[from, to)`
- **Multiple Data Types**: Supports FLOAT32, FLOAT16, and BF16
- **Dual Scale Mode**: Supports both Uniform mode and Random mode via `uniformV3ScaleMode` attribute
- **Performance**: All intermediate results stay in UB vector registers, eliminating HBM round-trips

## Mathematical Transformation

### Uniform mode (`uniformV3ScaleMode=0`)

Replaces `aclnnInplaceUniform` chain (`from`/`to` are float):
```
x = generate_uniform_random()   # generates [0, 1)
result = x * (to - from) + from
```

### Random mode (`uniformV3ScaleMode=1`)

Replaces `aclnnInplaceRandom` chain (`from`/`to` are integer-valued floats):
```
x = generate_uniform_random()   # generates [0, 1)
result = x * to - (x * from - from)
```

Both formulas are mathematically equivalent to `x * (to - from) + from`, but use different computation orders for floating-point precision reasons.

## Usage Example

```cpp
#include "random/stateless_random_uniform_v3/op_api/stateless_random_uniform_v3.h"

// Parameters
auto self = CreateTensor(shape, DataType::DT_FLOAT);
uint64_t seed = 12345;
uint64_t offset = 0;
float from = 10.0f;
float to = 20.0f;
int32_t uniformV3ScaleMode = 0;  // 0 = Uniform mode, 1 = Random mode

// Execute
auto executor = CREATE_EXECUTOR();
auto result = l0op::StatelessRandomUniformV3(self, seed, offset, from, to, uniformV3ScaleMode, executor.get());
```

## Comparison with Original Implementation

### Original: Uniform mode (aclnn_uniform.cpp, 3 operators)
```cpp
auto uniformOut = l0op::StatelessRandomUniformV2(self, seed, offset, executor);
auto mulsOut = l0op::Muls(uniformOut, to - from, executor);
auto computeOut = l0op::Add(mulsOut, fromTensor, executor);
```

### Original: Random mode (aclnn_random.cpp, 5 operators)
```cpp
auto uniformOpOut = l0op::StatelessRandomUniformV2(self, seed, offset, executor);
auto mulFromOut = l0op::Muls(uniformOpOut, from, executor);
auto temp = l0op::Sub(mulFromOut, fromTensor, executor);
auto mulToOpOut = l0op::Muls(uniformOpOut, to, executor);
auto computeOut = l0op::Sub(mulToOpOut, temp, executor);
```

### New: StatelessRandomUniformV3 (1 operator, both modes)
```cpp
auto computeOut = l0op::StatelessRandomUniformV3(self, seed, offset, from, to, uniformV3ScaleMode, executor);
```

## Benefits

1. **Reduced Kernel Launches**: 3 or 5 kernel launches reduced to 1
2. **Lower Memory Footprint**: No intermediate tensors in HBM
3. **Better Performance**: All computation stays in UB vector registers
4. **Simpler Code**: Cleaner API usage

## Architecture Support

- **Target**: Ascend950 (AIV)
- **Algorithm**: Philox-4x32-10 (only supported algorithm)
- **Precision**: FLOAT32, FLOAT16, BF16

## Files Structure

```
stateless_random_uniform_v3/
├── CMakeLists.txt                                    # Top-level build config
├── README.md
├── op_api/
|   ├── stateless_random_uniform_v3.h             # ACLNN API header
│   └── stateless_random_uniform_v3.cpp           # ACLNN API implementation
├── op_host/
│   ├── CMakeLists.txt
│   ├── stateless_random_uniform_v3_def.cpp           # OpDef registration
│   └── arch35/
│       ├── stateless_random_uniform_v3_tiling_arch35.h    # Tiling class declaration
│       └── stateless_random_uniform_v3_tiling_arch35.cpp  # Tiling implementation
|
├── op_kernel/
│   ├── stateless_random_uniform_v3.cpp               # Kernel entry
│   └── arch35/
│       └── stateless_random_uniform_v3.h             # Kernel class implementation
└── examples/
    └── arch35/
        └── test_aclnn_stateless_random_uniform_v3.cpp  # Test example
```