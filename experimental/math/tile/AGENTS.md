## 设计文档 checklist
官方链接：https://docs.qq.com/sheet/DUHVGUFdmSFRjVFFU?tab=000001
设计文档包含内容及各部分内容具体要求：
一、需求背景
1.1 需求来源
示例：通过社区任务完成开源仓算子贡献的需求
1.2 背景介绍
1.2.1 XXX算子实现优化
要求包含TBE算子源码获取路径和算子信息库路径（需包含文件名，结合aclnn接口判断参考的文件是否正确）
1.2.2 XXX算子现状分析
1.2.2.1 TBE算子支持的数据类型和数据格式
要求和算子信息库要求保持一致
1.2.2.2 TBE算子实现描述
要求对TBE实现逻辑和实现方案进行详细描述，与TBE源码逻辑完全一致
1.2.2.3 TBE算子实现流程图
要求与TBE源码逻辑完全一致（需要重点关注）
二、需求分析
2.1 外部组件依赖
根据实际情况选择已适配的外部依赖
2.2 内部适配模块
根据实际情况选择已适配的内部模块
2.3 需求模块设计
2.3.1 AscendC算子原型
除《算子任务书》中不要求适配的部分外，其他TBE算子对齐
2.3.1 AscendC算子相关约束
填写与TBE算子相比缺失那些功能
三、需求详细设计
3.1 使能方式
根据实际开发任务，适配算子调用框架，当前主要是ACLNN
3.2 需求总体设计
3.2.1 host侧设计
3.2.1.1 分核策略
描述算子数据分核策略
3.2.1.2 数据分块和内存优化策略
描述数据块切分策略和LocalMemory使用情况，需要给出详细描述和计算公式。
3.2.1.3 tilingKey规划策略
描述tilingKey的设置条件
3.2.2 kernel侧设计
3.2.2.1 kernel侧实现描述
描述Ascend C算子 kernel设计，与TBE源码流程保持一致
3.2.2.2 AscendC实现流程图
根据实际 AscendC 算子设计输出流程图（需要重点关注）
3.2.2.3 AscendC实现流程图与TBE流程图存在的差异点和原因
详细描述 AscendC 与TBE两者实现中存在的差异点，并给出原因
3.3 支持硬件
与《算子任务书》要求支持的硬件保持一致
3.4 算子约束限制
填写 AscendC 算子的约束限制，如不支持什么数据类型，参数只支持哪几种场景等
四、特性交叉分析
五、可维可测分析
5.1 精度标准/性能标准
精度不低于TBE，性能不低于TBE
5.2 兼容性分析

## 基于算子开源仓进行算子开发常见问题及解决方案
参考链接：https://gitcode.com/org/cann/discussions/37

## 算子开发指南
请参考开源仓[AI Core算子开发指南](https://gitcode.com/cann/ops-math/blob/master/docs/zh/develop/aicore_develop_guide.md)进行开发,注意和自定义算子工程方式有差异，可参考已贡献算子sqrt:https://gitcode.com/cann/ops-math/tree/master/experimental/math/sqrt

## 算子提交验收标准
算子提交验收前请确保设计文档审核通过，同时需要进行充分自验，以减少验收不通过风险。
自验建议使用开源算子测试工具[AscendOpTest](https://gitee.com/sutonghua/ascendoptest)，使用指导参考代码仓中Readme。
代码检视过程中的常见问题[codecheck和SIG审核清单](https://docs.qq.com/sheet/DUndaV25mc0xqc25i?tab=000002)，需要提前对照检查。
具体检查项和要求如下：
1、是否签署CLA
2、是否通过CI校验
3、代码工程检查
算子op_host/下的config目录和文件不再需要；
根据业务情况确定op_host/infershape.cpp是否存在；
根据业务情况确定${op_name}/op_graph是否存在；
op_host实现文件需要拆分为${op_name}_def.cpp ${op_name}_tiling.cpp。kernel需要实现 算子声明实现分离，tilingdata使用标准C++形式、tilingKey使用tilingKey模板形式注册；
合入的提交需要合并成一个；
4、代码风格检查
代码缩进风格保持一致；
host数据类型转换，建议使用C++风格static_cast<>()；
超大函数检测；
合理安排空行；
BLOCK_SIZE不建议硬编码为32；
const建议改为constexpr，可以在编译时确定，避免运行时开销；
代码及函数风格检查；
检查变量名称含义清晰，防止歧义；
5、代码安全检查
头文件需要加入条件编译，防止编译冲突；
变量相除前需要除零检测；
coreNum <= 0，ubSize <= 0 均可能是非法值，建议修改判断条件；
建议在使用context指针前判断其是否为nullptr；
抛出异常前请打印ERROR日志；
6、代码实现检查
*_tiling.cpp, *_infershape.cpp, *_graph_infer.cpp中的函数要加上static；
kernel侧使用AscendC::Cast时需要注意RoundMode的选择，尽可能减小数据误差；
建议不要使用数据类型区分tilingKey，会导致编译出来的算子二进制文件膨胀；
检查每个代码文件，license是否满足要求；

aicoreConfig.DynamicCompileStaticFlag(true)
.DynamicFormatFlag(false)
.DynamicRankSupportFlag(true)
.DynamicShapeSupportFlag(true)
.NeedCheckSupportFlag(false)
.PrecisionReduceFlag(true)
.ExtendCfgInfo("opFile.value", "select_v2_apt");等冗余内容不需要；

冗余的数据类型强转：不支持同数据类型强转，比如uint强转uint；
def.cpp文件中算子原型部分需要支持要求的数据类型和数据格式；
\${op_name}_tiling.cpp中GET_TPL_TILING_KEY()需要去除魔鬼数字;；
代码中不要出现任何打印及调试内容;
检查代码注释，需要保证注释内容不能为冗余代码，且注释内容不能存在错误;
代码实际逻辑需要和算子设计匹配;
标量密集型计算检查;
7、README检查
贡献仓算子README格式：参考贡献仓 select_v2算子： https://gitcode.com/cann/ops-math/tree/master/experimental/math/select_v2；
算子的READMR.md中需要包含贡献说明：需要在README中补充相关内容，参考https://gitcode.com/cann/ops-math/tree/master/experimental/math/select_v2；
README链接检查：README中所有链接均要点击，确认为可访问地址。





