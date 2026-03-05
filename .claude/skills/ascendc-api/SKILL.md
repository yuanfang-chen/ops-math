---
name: ascendc-api
description: 查询 AscendC API 官方文档，获取函数原型、参数说明、约束条件等信息。当用户需要了解AscendC API用法、查看函数原型、确认参数约束时使用此skill。触发场景包括：用户提到"AscendC API"、"查看API"、"DataCopy用法"、"Matmul API"、"同步API"等，或者在开发算子过程中需要了解某个API的具体用法。
---

# AscendC API 查询

## 快速参考

详细 API 索引请参阅：`references/api_index.md`

## 核心概念

### 数据结构

**LocalTensor**: UB中的本地tensor
```cpp
LocalTensor<T> local = que.AllocTensor<T>();
que.FreeTensor(local);
T value = local.GetValue(offset);
local.SetValue(offset, value);
```

**GlobalTensor**: GM中的全局tensor
```cpp
GlobalTensor<T> gmTensor;
gmTensor.SetGlobalBuffer((__gm__ T*)addr);
```

**TQue**: 队列管理器
```cpp
TQue<TPosition::VECIN, 1> que;
LocalTensor<T> local = que.AllocTensor<T>();
que.EnQue(local);
LocalTensor<T> local = que.DeQue<T>();
que.FreeTensor(local);
```

### 数据搬运

**DataCopyPad**: 带填充的数据拷贝
```cpp
// GM → UB
DataCopyPad(localTensor, gmTensor, copyParams, padParams);
PipeMte2ToS();

// UB → GM
DataCopyPad(gmTensor, localTensor, copyParams);
PipeMte3ToS();
```

### 同步机制

**事件同步**:
```cpp
event_t eventID = GetTPipePtr()->FetchEventID(HardEvent::MTE2_S);
SetFlag<HardEvent::MTE2_S>(eventID);
WaitFlag<HardEvent::MTE2_S>(eventID);
```

**流水线屏障**:
```cpp
PipeBarrier<PIPE_V>();  // Vector操作间同步
```

**多核同步**:
```cpp
AscendC::SyncAll();
```

## 常用API索引

| 分类 | API | 说明 |
|-----|-----|-----|
| **数据结构** | LocalTensor | UB本地tensor |
| | GlobalTensor | GM全局tensor |
| | TQue | 队列管理器 |
| **数据搬运** | DataCopyPad | 带填充数据拷贝 |
| | DataCopyExtParams | 数据拷贝参数 |
| **计算** | Add/Mul/Sub/Div | 四则运算 |
| | Muls/Adds | 标量运算 |
| | Cast | 类型转换 |
| **同步** | PipeBarrier | 流水线屏障 |
| | SyncAll | 多核同步 |
| **工具** | GetBlockIdx | 获取核索引 |
| | GetUserWorkspace | 获取用户workspace |

## 在线查询（需网络）

```bash
# 搜索 API
curl -s -L "https://www.hiascend.com/document/detail/zh/canncommercial/850/API/ascendcopapi/atlasascendc_api_07_0003.html" | grep -oP 'atlasascendc_api_07_[0-9]+\.html' | head -20

# 获取详情（替换编号）
curl -s -L "https://www.hiascend.com/document/detail/zh/canncommercial/850/API/ascendcopapi/atlasascendc_api_07_<编号>.html" | sed 's/<[^>]*>//g'
```

**注意**:
- 当前使用 CANN 8.5.0 文档
- 复杂 API 建议直接访问网页查看完整示例
