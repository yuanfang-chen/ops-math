# HardSwish Operator

## Overview

HardSwish is an activation function commonly used in neural networks, particularly in MobileNetV3 architecture. It's a computationally efficient approximation of the Swish function.

## Mathematical Formula

The HardSwish function is defined as:

```
HardSwish(x) = x * min(max(x + 3, 0), 6) / 6
```

This can be decomposed into:
- If x <= -3: output = 0
- If x >= 3: output = x
- Otherwise: output = x * (x + 3) / 6

## Supported Data Types

- **Input/Output**: FLOAT16, FLOAT32

## Supported Chips

- **ascend910b**

## Operator Implementation

This operator is implemented using pure AscendC API without ATVOSS framework, featuring:

- **Double Buffering**: Uses 2 buffers for input and output to improve pipeline efficiency
- **Multi-core Parallelism**: Automatically distributes work across available AI cores
- **UB Tiling**: Optimized memory access pattern with UB (Unified Buffer) tiling

## Directory Structure

```
hardswish/
├── CMakeLists.txt              # Build configuration
├── README.md                   # This file
├── op_host/                    # Host-side implementation
│   ├── hardswish_def.cpp      # Operator definition and registration
│   ├── hardswish_infershape.cpp # Shape inference
│   └── hardswish_tiling.cpp   # Tiling strategy
├── op_kernel/                  # Device-side kernel implementation
│   ├── hardswish.h            # Kernel class definition
│   ├── hardswish.cpp          # Kernel entry point
│   ├── hardswish_tiling_data.h # Tiling data structure
│   └── hardswish_tiling_key.h # Tiling key definitions
└── examples/                   # Usage examples
```

## Build Instructions

### Build the operator

```bash
cd /path/to/ops-math
bash build.sh --pkg --soc=ascend910b --ops=hardswish -j16
```

### Run example (if available)

```bash
bash build.sh --run_example hardswish eager cust --vendor_name=custom
```

## Performance Characteristics

- **Memory Access**: Optimized with double buffering to hide memory latency
- **Computation**: Efficient element-wise operations using AscendC vector instructions
- **Parallelism**: Scales with the number of AI cores available

## Algorithm Details

The implementation follows these steps:

1. **CopyIn**: Load input data from global memory to UB
2. **Compute**: Execute HardSwish computation:
   - Add 3 to input: `tmp = x + 3`
   - Apply ReLU: `tmp = max(tmp, 0)`
   - Apply ReLU6: `tmp = min(tmp, 6)`
   - Scale by 1/6: `tmp = tmp / 6`
   - Multiply by input: `y = x * tmp`
3. **CopyOut**: Store result from UB to global memory

## References

- [MobileNetV3 Paper](https://arxiv.org/abs/1905.02244)
- [Searching for MobileNetV3](https://arxiv.org/abs/1905.02244)

## License

Copyright (c) 2025 Huawei Technologies Co., Ltd. Licensed under CANN Open Software License Agreement Version 2.0.
