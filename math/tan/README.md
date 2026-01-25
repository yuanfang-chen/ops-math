# Tan

本算子实现了正切函数功能：y = tan(x)。

## 算子功能

计算输入张量x中每个元素的正切值。

## 支持的数据类型

- Float16 (DT_FLOAT16)
- Float32 (DT_FLOAT)
- BFloat16 (DT_BF16) - 仅支持Ascend910B及以上芯片
- Int32 (DT_INT32) - 通过AICPU实现

## 目录结构

```
tan/
├── op_host/              # 算子定义和接口
│   └── op_api/
│       ├── tan.h         # 算子头文件
│       ├── tan.cpp       # 算子实现
│       ├── aclnn_tan.h   # aclnn接口头文件
│       └── aclnn_tan.cpp # aclnn接口实现
├── op_kernel/            # 算子内核实现
│   ├── tan_apt.cpp       # 内核入口文件
│   └── arch35/
│       ├── tan_dag.h           # DAG定义
│       ├── tan_struct.h        # 模板结构定义
│       └── tan_tilingdata.h    # 平铺数据结构
├── examples/             # 使用示例
│   └── test_aclnn_tan.cpp
├── tests/               # 测试文件
│   └── ut/
│       └── op_host/     # 单元测试
├── docs/                # 文档
└── README.md            # 本文件
```

## 使用示例

参考`examples/test_aclnn_tan.cpp`文件，展示了如何调用aclnnTan接口。

## 编译运行

```bash
# 编译tan算子
bash build.sh --pkg --soc=ascend910b --ops=tan -j16

# 运行示例
bash build.sh --run_example tan eager cust --vendor_name=custom
```

## 实现说明

算子支持AICore和AICPU两种执行模式：
- AICore: 支持Float16、Float32、BFloat16数据类型
- AICPU: 支持Int32及其他数据类型