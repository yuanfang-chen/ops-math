# HardSwish

## 概述

HardSwish 是 MobileNetV3 中提出的激活函数，是 Swish 激活函数的硬量化版本。

### 数学公式

```
y = x * ReLU6(x + 3) / 6
```

**分段函数**：
- 当 x ≤ -3 时，y = 0
- 当 -3 < x < 3 时，y = x * (x + 3) / 6
- 当 x ≥ 3 时，y = x

## 支持的数据类型

| 输入类型 | 输出类型 |
|---------|---------|
| float16 | float16 |
| float32 | float32 |
| bfloat16 | bfloat16 |

## 支持的芯片

- Ascend910B
- Ascend910_93
- Ascend950

## 编译

```bash
cd ops-math
bash build.sh --ops=hard_swish --soc=Ascend910B -j8
```

## 使用示例

```cpp
#include "aclnnop/aclnn_hard_swish.h"

// 创建输入tensor
aclTensor* x;
aclTensor* y;

// 调用算子
uint64_t workspaceSize = 0;
aclnnHardSwishGetWorkspaceSize(x, y, &workspaceSize);
aclnnHardSwish(workspace, workspaceSize, x, y);
```

## 参考

- [MobileNetV3 Paper](https://arxiv.org/abs/1905.02244)
- [PyTorch HardSwish](https://pytorch.org/docs/stable/generated/torch.nn.functional.hardswish.html)
