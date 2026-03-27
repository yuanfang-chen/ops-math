# ReduceLogSumExp 算子开发任务

# 任务说明

技术标签：算子开发

# 任务描述

参考版本内置算子的TBE实现，在昇腾NPU上使用Ascend C编程语言实 现相同功能的算子。要求完成算子设计，算子开发及算子测试任务。验收 后需将该算子提交到算子开源仓。

# 任务详情

1. 参考内置算子实现，需实现相同功能，包含相同数据类型和相同数据格式，其 中int64，double数据类型可暂不支持，广播操作可暂不支持。
2. 算子性能要求持平原有 TBE实现算子，当前可暂只支持在使用所有核进行计 算时性能需不低于原有TBE算子 $9 5 \%$ 。
3. 算子设计文档需根据模板填写规范，并通过华为评审。
4. TBE参考实现：
 kernel 实现：

```txt
/usr/local/Ascend/ascend-toolkit/latest/opbuilt-in/op_impl/ai_core/tbe/impl/dynamic/ 
```

 算子原型：

```txt
/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op Proto/inc/ 
```

 算子信息库：

```txt
/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/config/ascend910b 
```

# 验收规则

1. 提交验收申请：联系昇腾小助手，提交以下三个交付件进行验收：
1、 开源算子仓 fork 的个人代码仓链接，每个算子含算子工程代码、算子 README文档、多个aclnn调用测试代码和多个图模式调用测试代码。
2、 测试用例文档（根据算子输入输出自行设计，覆盖所有场景，可先提交华 为检视）、测试自验证报告（参考 xxx算子自验证报告，包括每个算子多 个aclnn测试用例和图模式测试用例执行的打屏日志或截图以证明自验证 通过，整体测试通过截图，性能数据截图）。
3、 算子设计文档，参考模板。
2. 验收结果反馈：验收以提交验收申请时的代码为准，72小时内反馈验收结果， 如代码更新请重新提交验收申请，验收时间同步刷新。
3. PR 申请合入：验收通过后在算子开源仓提交 PR 申请合入。
4. 自验证用例
参考提供的 TBE 算子自行设计，验收时会使用泛化数据进行验收。

# 验收标准

精度：
float：1e-4
float16:1e-3
bfloat16:1e-3
其他数据类型无精度误差
性能：持平TBE算子性能

# 【特别注意】

1、需实现泛化功能；

# 开发环境要求

Atlas A2 训练系列产品。
如需环境请联系昇腾小助手
CANN 版本：开源仓指定 CANN 版本

# 参考内容

文档： Ascend C 算子开发文档
文档： TBE 算子开发文档
文档：算子开发接口文档
课程： Ascend C 在线课程

# TBE 整体计算流程图

以下流程图使用 Graphviz 重绘，渲染产物见 [figures](./figures/) 目录。

图 1 TBE 整体计算流程图
源文件：[reduce_log_sum_exp_tbe_flow.dot](./figures/reduce_log_sum_exp_tbe_flow.dot)

![ReduceLogSumExp TBE 整体计算流程图](./figures/reduce_log_sum_exp_tbe_flow.svg)

TBE 参考链路说明：

1. 前处理阶段负责把输入整理到通用复合算子容易处理的连续布局。
2. 数值主体采用 `max + log(sum(exp(x - max)))` 稳定公式，避免直接 `exp(x)` 时在大值输入上溢出。
3. 后处理阶段根据 `keep_dims` 决定是否保留规约轴，并把中间结果回写到用户输出。

# AscendC 整体计算流程图

图 2 AscendC 整体计算流程图
源文件：[reduce_log_sum_exp_ascendc_flow.dot](./figures/reduce_log_sum_exp_ascendc_flow.dot)

![ReduceLogSumExp AscendC 整体计算流程图](./figures/reduce_log_sum_exp_ascendc_flow.svg)

AscendC 设计要点：

1. Host 侧不直接依赖输入是否为连续 `ND`，而是把规约拓扑浓缩成 `mode_key + dims/strides + 计数信息`，让 Kernel 只关心执行形态。
2. Kernel 侧将热路径拆成 `AllReduce / ConsecutiveLastAxis / ConsecutiveInnerAxis` 三类专门实现，同时保留 `Generic` 兜底，以兼顾性能和泛化。
3. `ConsecutiveInnerAxis` 采用按输出线性区间切核，而不是仅按 `outer_size` 切分；这对 `outer_size` 较小但 `inner_size * output_count` 较大的场景更有利。

# 当前实现对齐点

1. Host 侧显式完成 axes 归一化、模式判定和 blockDim/workspace 规划，避免 kernel 内部承担过多标量密集逻辑。
2. Kernel 侧把连续热路径拆为 `AllReduce / ConsecutiveLastAxis / ConsecutiveInnerAxis` 三类专门实现，并保留 `Generic` 泛化兜底。
3. `profile` 与 `compare_tbe` 场景要求实际解析到自定义 `libcust_opapi.so`，否则测到的是系统 `libopapi.so` 所对应的内置复合链路，不能作为自定义算子性能结论。
