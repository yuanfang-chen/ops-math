# hard_swish 需求文档

## 基本信息
- **算子名称**: hard_swish
- **数学公式**: 
  - `hard_swish(x) = x * hard_sigmoid(x)`
  - 其中 `hard_sigmoid(x) = clamp(x + 3, 0, 6) / 6`
  - 等价于: `hard_swish(x) = x * min(max(x + 3, 0), 6) / 6`
- **仓规划**: ops-math/math/hard_swish
- **目标芯片**: ascend910B

## 输入输出规格

### 输入
- **x**: 
  - shape: [任意维度]
  - dtype: float16, float32
  - format: ND
  - 说明: 输入张量

### 输出
- **y**:
  - shape: [与输入 x 相同]
  - dtype: [与输入 x 相同]
  - format: ND
  - 说明: 输出张量，存储 hard_swish 计算结果

## 数据类型支持
- [x] float16
- [x] float32
- [ ] bfloat16 (ascend910B 支持，可选)

## 精度要求
- **float16**: 双千分之一（相对误差 <= 0.001）
- **float32**: 双万分之一（相对误差 <= 0.0001）

## 目标环境
- **服务器类型**: Atlas A2 训练系列产品 / Atlas A2 推理系列产品
- **AI Core 数量**: ascend910B 核数不高于 24
- **CANN 版本**: 8.5.0
- **CANN 安装路径**: /home/Developer/Ascend

## 约束条件
1. **芯片限制**: 仅支持 ascend910B，不支持其他芯片
2. **数据格式**: 支持 ND 格式
3. **内存对齐**: 输入输出需满足 Ascend C 内存对齐要求（32 字节）
4. **shape 限制**: 输入 shape 总元素数需大于 0

## 性能预期
- 本算子为单输入单输出的逐元素计算算子，预期性能良好
- 目标：充分利用 Vector 计算单元，达到较高的计算效率
- 参考同类算子（如 abs、relu）的性能表现

## 算子特点
1. **计算类型**: 逐元素计算（Element-wise Operation）
2. **实现难度**: 中等
   - 需要实现 clamp、加法、乘法、除法等基础运算
   - 可使用 Ascend C 高级 API 或基础 API 实现
3. **优化方向**: 
   - 双缓冲优化
   - 流水线并行
   - 向量化计算

## 参考实现
- PyTorch: `torch.nn.functional.hardswish(x)`
- 公式: `hard_swish(x) = x * F.relu6(x + 3) / 6`

## 开发计划
1. **Phase 1**: 基础功能实现，支持 float16/float32，简单 tiling
2. **Phase 2**: 功能完善，边界处理，完整测试覆盖
3. **Phase 3**: 性能优化（可选），双缓冲、流水线优化

## 验收标准
1. 功能正确性：所有测试用例通过
2. 精度达标：fp16 双千分之一，fp32 双万分之一
3. 代码质量：符合 Ascend C 编码规范
4. 文档完整：README、API 文档齐全
