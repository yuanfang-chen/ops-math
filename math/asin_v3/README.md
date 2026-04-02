# asin_v3 算子

## 概述

asin_v3 是一个计算反正弦（arcsin）的逐元素算子，支持 Ascend950 (arch35) 平台。

## 支持的数据类型

- fp16 (half)
- fp32 (float)
- bf16 (bfloat16)

## 编译方法

### 环境准备

```bash
# 设置 CANN 环境变量
source ${ASCEND_HOME_PATH}/set_env.sh
```

### 编译算子

```bash
cd /mnt/workspace/gitCode/cann/ops-math
bash build.sh --pkg --soc=ascend950 --ops=asin_v3 --vendor_name=custom -j16
```

### 安装算子

```bash
./build_out/*.run --install-path=$ASCEND_HOME_PATH
```

### 编译测试程序

```bash
bash build.sh --run_example asin_v3 eager cust --vendor_name=custom
```

## 迭代一实现范围

- 数据类型：fp16
- 数据量：小数据量（totalLength * sizeof(half) <= 248KB）
- Tiling 模式：TILE_MODE=0（单次处理）

## 文件结构

```
asin_v3/
├── CMakeLists.txt                          # 构建配置
├── README.md                               # 本文件
├── docs/                                   # 文档
│   ├── DESIGN.md                           # 详细设计
│   ├── PLAN.md                             # 迭代计划
│   └── LOG.md                              # 开发日志
├── op_host/                                # Host侧实现
│   ├── asin_v3_def.cpp                     # 算子定义
│   ├── asin_v3_infershape.cpp              # Shape推导
│   └── arch35/                             # Ascend950实现
│       ├── asin_v3_tiling_arch35.h         # Tiling头文件
│       └── asin_v3_tiling_arch35.cpp       # Tiling实现
├── op_kernel/                              # Kernel侧实现
│   ├── asin_v3_apt.cpp                     # Kernel入口
│   └── arch35/                             # Ascend950实现
│       ├── asin_v3_dag.h                   # DAG定义
│       ├── asin_v3_tiling_data.h           # TilingData结构
│       └── asin_v3_tiling_key.h            # TilingKey定义
└── tests/                                  # 测试代码
    ├── ut/                                 # 单元测试
    └── st/                                 # 系统测试
```

## 验收标准

- [x] 所有代码文件已生成
- [ ] 编译通过，无错误
- [ ] Kernel 二进制文件已生成
