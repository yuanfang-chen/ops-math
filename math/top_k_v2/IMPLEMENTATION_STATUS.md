# TopKV2 ascend910b 特化模板实现状态

## 1. 目标

针对单个网络用例实现极致性能优化的 top_k_v2 特化模板：
- **输入**: 1D tensor, shape=(154256400,), dtype=bfloat16
- **K**: 794880
- **属性**: dim=-1, sorted=true, largest=true
- **输出**: values (bf16, shape=(794880,)), indices (int32, shape=(794880,))
- **目标芯片**: A2 (ascend910b / 910B3)

## 2. 文件清单

### 新增文件（9 个）
| 文件 | 说明 |
|------|------|
| `op_host/ascend910b/top_k_v2_tiling.h` | 910b TilingData 定义 (TopKV2TilingData910b, 9 个 uint32 字段) |
| `op_host/ascend910b/top_k_v2_tiling.cpp` | 910b tiling 计算，核数动态获取，调用 GetTopKMaxMinTmpSize |
| `op_host/config/ascend910b/top_k_v2_binary.json` | 单条配置：bf16 input + int32 indices |
| `op_host/config/ascend910b/top_k_v2_simplified_key.ini` | 简化 key |
| `op_kernel/top_k_v2.cpp` | 910b 独立 kernel 入口，仅 TILING_KEY_IS(5002) |
| `op_kernel/top_k_v2_910b_specialized.h` | 特化 kernel 类 (TopKV2Specialized910b) |
| `op_kernel/top_k_v2_tiling_data.h` | kernel 侧 TilingData 裸 struct |
| `op_kernel/top_k_v2_tiling_key.h` | TilingKey 常量 5002 |
| `IMPLEMENTATION_STATUS.md` | 本文件 |

### 修改文件（2 个）
| 文件 | 变更 |
|------|------|
| `op_host/top_k_v2_def.cpp` | 新增 `AddConfig("ascend910b", ...)`, opFile.value="top_k_v2" |
| `CMakeLists.txt` | SUPPORT_COMPUTE_UNIT 追加 "ascend910b", SUPPORT_TILING_DIR 追加 "ascend910b" |

### 不变文件
- `op_host/top_k_v2_infershape.cpp` — 与平台无关
- `op_host/arch35/*` — ascend950 tiling 完全不动
- `op_kernel/arch35/*` — ascend950 kernel 20 个文件完全不动
- `op_kernel/top_k_v2_apt.cpp` — ascend950 kernel 入口不动

## 3. 架构设计

### 3.1 为什么需要独立 kernel 入口

ascend950 的 `top_k_v2_apt.cpp` include 了 `arch35/` 下的 regbase 头文件，这些头文件使用 regbase API，在 910b 上不存在。因此 910b 必须使用独立的 kernel 入口文件 `top_k_v2.cpp`。

`_def.cpp` 中通过 `opFile.value` 区分：
- ascend950: `opFile.value = "top_k_v2_apt"` → 编译 `top_k_v2_apt.cpp`
- ascend910b: `opFile.value = "top_k_v2"` → 编译 `top_k_v2.cpp`

### 3.2 为什么 tiling 放在 `op_host/ascend910b/` 子目录

CMakeLists 的 `add_tiling_sources()` 函数（cmake/func.cmake:507）glob 模式为：
```
${SOURCE_DIR}/op_host/*_tiling*.cpp  ${SOURCE_DIR}/op_host/${tiling_dir}/*_tiling*.cpp
```
它**总是**包含 `op_host/` 根目录下的 `*_tiling*.cpp`。如果 910b tiling 放在根目录，ascend950 编译时也会编译它，导致 `IMPL_OP_OPTILING(TopKV2)` 重复注册链接错误。

放在 `ascend910b/` 子目录后，通过 `SUPPORT_TILING_DIR = "arch35" "ascend910b"` 实现平台隔离。

### 3.3 为什么 binary.json 命名为 `top_k_v2_binary.json`

构建脚本 `build_binary_opc_gen_task.sh` 的 `get_binary_config_file()` 函数使用 `opFile.value` 作前缀搜索：
- 如果 opFile 以 `_apt` 结尾，去掉后缀再搜
- 否则直接用 opFile 值搜

搜索路径优先级 1：`build/tbe/config/{soc}/{opFile_stripped}/{opFile_stripped}_binary.json`

910b 的 `opFile.value = "top_k_v2"`，stripped 后仍为 `top_k_v2`，搜索路径为 `build/tbe/config/ascend910b/top_k_v2/top_k_v2_binary.json`。config 目录名 `top_k_v2` 来自 CMake 的 OPTYPE，所以文件名必须是 `top_k_v2_binary.json`。

### 3.4 Tiling 读取方式

Host 侧使用 `BEGIN_TILING_DATA_DEF` 宏定义 `TopKV2TilingData910b`，通过 `SaveToBuffer` 序列化。

Kernel 侧使用裸 struct `TopKV2TilingData910bKernel`（字段完全一致），通过 `__gm__` 指针直接 cast 读取：
```cpp
const __gm__ TopKV2TilingData910bKernel* tilingPtr =
    reinterpret_cast<const __gm__ TopKV2TilingData910bKernel*>(tiling);
```

不能用 `GET_TILING_DATA` 宏（需要 `REGISTER_TILING_DATA_CLASS`），而 arch35 已经注册了 `TopKV2 → TopKV2TilingDataSimd`，不能重复注册。

### 3.5 Tiling 参数

| 字段 | 值 (910B3, 40 核) | 说明 |
|------|-------------------|------|
| coreNum | 40 | GetCoreNumAiv() 动态获取 |
| perCoreElements | 3,856,410 | TOTAL_ELEMENTS / coreNum |
| tailCoreElements | 3,856,410 | 尾核（恰好整除） |
| numTileDataSize | 3,840 | 每批搬入 UB 的 bf16 元素数 |
| tileNum | 1,005 | ceil(perCoreElements / numTileData) |
| tailTileSize | 2,010 | perCoreElements % numTileData |
| mergeStages | 6 | ceil(log2(40)) |
| mergeChunkSize | 1,920 | K(794880) / 414 = 1920，整除 K |
| topkApiTmpSize | 由 GetTopKMaxMinTmpSize 计算 | TopK<float> API 临时空间 |

workspace = coreNum × K × 6 + 3 × K × 6 ≈ 195MB

## 4. 核心算法

### 4.1 总体流程

```
Process():
  PhaseLocal()        — 每核处理自己的数据分片
  PipeBarrier + SyncAll  — 全核同步
  PhaseMerge()        — 跨核归并 + 输出
```

### 4.2 PhaseLocal

每核处理 ~3.86M 个 bf16 元素，分 ~1005 个 tile（每 tile 3840 个元素）。

**CopyInTile**: GM → UB
1. AllocTensor bf16[3840] 从 inQueueX_
2. Duplicate 填充 BF16_MIN（-30000.0f）用于 padding
3. V_MTE2 事件同步（Vector 完成后 MTE2 才开始）
4. DataCopyPad 从 inputGm_ 搬入实际数据

**LocalTopK**: 对每个 tile 做排序
1. DeQue bf16 数据
2. Cast bf16 → float（因为 910b TopK 不支持 bf16）
3. **TopK<float>** 排序（k=tileSize，全量排序）
4. 用 TopK 返回的 indices 从原始 bf16 数据 gather 值
5. 写入 workspace：bf16 values + int32 indices（加全局偏移）

只写前 K 个元素到 workspace（前 ~207 个 tile），剩余 ~798 个 tile 由 CoreAggregate 处理。

**CoreAggregate**: 合并 overflow tiles 与 workspace
- 从 GM 读取 overflow tile
- Cast 成 float，与 workspace 尾部 chunk 拼接
- TopK<float> 从 2×chunkSize 中选 top chunkSize
- 赢家写回 workspace

### 4.3 PhaseMerge

log2(coreNum) = 6 轮分层归并。

**MergePair**: 两核 workspace 逐 chunk 合并
1. 读 srcA chunk bf16 → Cast float
2. 读 srcB chunk bf16 → Cast float
3. 拼接 2×mergeChunkSize float
4. TopK<float>(k=mergeChunkSize) 选 top
5. Cast 回 bf16，写入 scratch workspace
6. 回拷到 dst workspace

**WriteFinalOutput**: Core 0 逐 chunk 从 workspace 搬到 GM 输出。

## 5. 已验证通过的部分

| 组件 | TTK 真机验证 | 说明 |
|------|------------|------|
| Init (UB 分配) | ✅ PASS | 131KB < 192KB UB |
| CopyInTile (单 tile GM→UB) | ✅ PASS | |
| PhaseLocal (全 1005 tile 循环 + 写 workspace) | ✅ PASS | 474μs, DYN_MEM: OK |
| SyncAll | ✅ PASS | |
| WriteFinalOutput (workspace→GM) | ✅ PASS | 694μs total, DYN_MEM: OK |
| **LocalTopK (TopK\<float\> 调用)** | ❌ AIC_ERROR | 见问题 1 |
| **CoreAggregate (TopK\<float\> 调用)** | ❌ AIC_ERROR | 见问题 1 |
| **MergePair (TopK\<float\> 调用)** | ❌ AIC_ERROR | 见问题 1 |

## 6. 未解决的问题

### 问题 1：TopK<float> stack buffer 版本导致 AIC_ERROR（核心阻塞）

**现象**：只要 Process() 中包含 TopK<float> 调用，kernel 就 AIC_ERROR。不包含则正常运行。

**使用的 API 版本**（910b #else 分支，topk.h:295-317）：
```cpp
template <typename T, bool isInitIndex, bool isHasfinish, bool isReuseSrc,
    enum TopKMode topkMode>
void TopK(dstValue, dstIndex, src, srcIndex, finish,
          k, tilling, topKInfo, isLargest)  // 无 tmpLocal 参数
```

此版本内部通过 `PopStackBuffer<T, TPosition::LCM>` 分配临时空间，大小为 `tilling.tmpLocalSize`。

**可能原因**：
1. **LCM stack 空间不足**：编译参数 `--cce-aicore-stack-size=0x8000`（32KB），如果 TopK 需要的 tmpLocalSize 超过 32KB 的 LCM stack，运行时会栈溢出导致 AIC_ERROR
2. **TopkTiling 参数全零**：我们传入默认构造的 `TopkTiling emptyTiling`（全零字段），TopK API 内部依赖 tiling 参数做内存布局计算。全零参数可能导致非法内存访问
3. **inner 参数不满足对齐要求**：TopK API 对 `inner` 有隐式对齐要求（如必须 32B 对齐），传入的值可能不满足

**排查方向**：
- 尝试使用 **带 tmpLocal 参数的 TopK 版本**（topk.h:245-267），显式分配 tmp buffer 在 UB 中，绕过 LCM stack
- 但这需要知道精确的 tmpLocalSize，且 UB 空间有限（当前已用 131KB / 192KB）
- 或者在 Host tiling 中调用 `TopKTilingFunc()` 预计算完整 TopkTiling 结构体，传入正确参数
- 或者先尝试非常小的 inner 值（如 64）看是否能通过

### 问题 2：TopK API 不支持 bf16

**现象**：910b 的 TopK 高阶 API 只支持 half/float（topk.h 的 #else 分支无 RADIX_SELECT，内部 vbitsort/Muls 不支持 bf16）。

**当前方案**：Cast bf16→float → TopK<float> → 用 indices gather 原始 bf16 值。

**代价**：每个元素从 2B 变 4B，UB 用量翻倍。numTileData 从 7680 降到 3840 以适配 UB。

### 问题 3：Sort 高阶 API 也不支持 910b

`sort.h` 被 `#if __NPU_ARCH__ == 3510 || 5102 || 3003 || 3113` 守卫，910b（__NPU_ARCH__=2002）不在列表中。

基础排序指令（`RpSort16`、`MrgSort4`）在 910b 上也被标记为 unsupported。

### 问题 4：golden 函数 indices 类型不匹配

TTK golden 函数输出 `int64` indices，我们输出 `int32`。不影响 kernel 运行但会影响精度对比。需要修改 CSV 或 golden 函数适配。

## 7. UB 内存布局

当前分配（numTileData=3840, mergeChunkSize=1920）:

| Buffer | 位置 | 大小 | 用途 |
|--------|------|------|------|
| inQueueX_ | TQue VECIN | 7,680 B | bf16 tile 输入 |
| floatSrcBuf_ | TBuf VECCALC | 15,360 B | Cast 后的 float |
| topkDstValBuf_ | TBuf VECCALC | 15,360 B | TopK 输出 float values |
| topkDstIdxBuf_ | TBuf VECCALC | 15,360 B | TopK 输出 int32 indices |
| emptyIdxBuf_ | TBuf VECCALC | 32 B | TopK 空参数 |
| emptyFinishBuf_ | TBuf VECCALC | 32 B | TopK 空参数 |
| outValBuf_ | TBuf VECCALC | 7,680 B | bf16 输出 staging |
| outIdxBuf_ | TBuf VECCALC | 15,360 B | int32 输出 staging |
| mergeBuf_ | TBuf VECCALC | 57,600 B | 归并用复合 buffer |
| **合计** | | **134,464 B = 131 KB** | < 192 KB ✓ |

mergeBuf_ 内部布局（C=1920）:
- mergeFloatSrc: 2×C×4 = 15,360 B（拼接 float src for TopK）
- mergeIdxSrc: 2×C×4 = 15,360 B（拼接 int32 idx）
- mergeDstVal: C×4 = 7,680 B（TopK 输出 float）
- mergeDstIdx: C×4 = 7,680 B（TopK 输出 int32）
- mergeBf16A: C×2 = 3,840 B（bf16 chunk A）
- mergeBf16B: C×2 = 3,840 B（bf16 chunk B）
- mergeBf16Out: C×2 = 3,840 B（bf16 输出）

## 8. 编译流程

```bash
# 编译到 built-in 路径（不加 --ops，加 --jit 跳过二进制 kernel 编译）
cd ops-math
bash build.sh --pkg --soc=ascend910b --jit -j16

# 安装
bash build_out/cann-910b-ops-math_*.run --full --install-path=$ASCEND_HOME_PATH --quiet

# 仅修改 kernel .h 文件时快速更新
chmod u+w $ASCEND_HOME_PATH/opp/built-in/op_impl/ai_core/tbe/impl/ops_math/ascendc/top_k_v2/*.h
cp op_kernel/top_k_v2_910b_specialized.h \
   $ASCEND_HOME_PATH/opp/built-in/op_impl/ai_core/tbe/impl/ops_math/ascendc/top_k_v2/

# TTK 真机测试
cd opstest/ttk
rm -rf kernel_meta/dyn_op_top_k_v2_910b*
TORCH_DEVICE_BACKEND_AUTOLOAD=0 bash run.sh test.csv -s=false -d --pc=1 --ti=0
```

## 9. 下一步

1. **解决 TopK<float> AIC_ERROR**：
   - 方案 A：在 Host tiling 中调用 `TopKTilingFunc()` 预计算完整 TopkTiling，传入 kernel，使用带 tmpLocal 参数的 TopK 版本
   - 方案 B：不用 TopK API，自行实现基于 Compare+Select 向量操作的归并选择
   - 方案 C：将 numTileData 降到很小（如 128），测试 TopK stack buffer 是否在小 inner 下工作

2. **精度验证**：golden 函数 indices 类型需从 int64 改为 int32

3. **性能优化**：当前无排序的 PhaseLocal 已 474μs，加入排序和归并后需评估总耗时
