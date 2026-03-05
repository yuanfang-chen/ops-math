# Real Operator - AscendC Implementation

[![Status](https://img.shields.io/badge/status-Completed-blue.svg)

## 概述

This directory contains the AscendC implementation of the Real operator, which extracts the real part from complex numbers.

[![Status](https://img.shields.io/badge/License-CANN%20-blue.svg)](../LICENSE)

![Contribution](https://gitcode.com/alfengyuan/ops-math/contributions)

![Status](https://img.shields.io/badge/Status-Active-blue.svg)](https://gitcode.com/alfengyuan/ops-math/activity)

![Discussions](https://gitcode.com/org/cann/discussions)

)

![Contribution](https://gitcode.com/alfengyuan/ops-math/pulls)
![Stargazers](https://img.shields.io/badge/Stargazers-yellow.svg)](https://gitcode.com/alfengyuan/ops-math/stargazers)

[![Stargazers](https://img.shields.io/badge/Stargazers-0.svg)](https://gitcode.com/alfengyuan/ops-math/stargazers)
[![Fork](https://img.shields.io/badge/Fork-grey.svg)](https://gitcode.com/alfengyuan/ops-math/network/members)

[![Forks](https://img.shields.io/badge/Fork-grey.svg)](https://gitcode.com/alfengyuan/ops-math/network/members)
[![Issues](https://img.shields.io/badge/Issues-grey.svg)](https://gitcode.com/alfengyuan/ops-math/issues)
[![Issues](https://img.shields.io/badge/Issues-0.svg)](https://gitcode.com/alfengyuan/ops-math/issues)

## Functionality
Extracts the real part from complex numbers:
- **Input**: Complex tensor (complex64 or complex32)
- **Output**: Real-valued tensor (float or half)

## Implementation Details
The Real operator extracts the real part from complex numbers. The implementation follows these steps:
1. **Load**: Copy input complex tensor from global memory to local memory
2. **Extract**: For each complex element, extract the real part
3. **Store**: Store the real parts to output tensor

## Supported Data Types
- `complex64` → `float`
- `complex32` → `half`

## Files
- `op_kernel/arch35/real_dag.h`: DAG-based implementation
- `op_kernel/real_apt.cpp`: Main entry point
- `op_kernel/real_struct.h`: Tiling data structure
- `examples/test_real_apt.cpp`: Example usage

## Usage Example
```cpp
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "arch35/real_dag.h"

extern "C" __global__ __aicore__ void real(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    // Implementation handles complex64 -> float and complex32 -> half
}
```

## Performance
- Efficient vector processing using AscendC DAG framework
- Automatic tiling and memory management
- Optimized for A3 architecture

## Testing
Run the example:
```bash
cd math/real/examples
bash test_real_apt.sh
```

## References
- [PyTorch Documentation](https://pytorch.org/docs/stable/generated/torch.real.html)
- [AscendC Programming Guide](https://www.hiascenda.comsoftware/detail/zh-cn/topic_0000001778472011/)
- [CONTRIBUTING.md](../../CONTRIBUTING.md)

## License
CANN Open Software License Agreement Version 2.0
