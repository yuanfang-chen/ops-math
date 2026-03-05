# AscendC API 快速索引

## 一、数据结构

### LocalTensor
本地 tensor，存储在 UB 中。

```cpp
template <typename T>
class LocalTensor {
    LocalTensor<T> AllocTensor();
    void FreeTensor(LocalTensor<T>& tensor);
    T GetValue(const uint32_t offset);
    void SetValue(const uint32_t offset, const T value);
};
```

### GlobalTensor
全局 tensor，存储在 GM 中。

```cpp
template <typename T>
class GlobalTensor {
    void SetGlobalBuffer(__gm__ T* buffer);
    GlobalTensor<T> operator[](const uint64_t offset);
};
```

### TQue
队列管理器，管理 UB 中的 tensor。

```cpp
template <TPosition pos, uint32_t len>
class TQue {
    LocalTensor<T> AllocTensor();
    void EnQue(LocalTensor<T>& tensor);
    LocalTensor<T> DeQue();
    void FreeTensor(LocalTensor<T>& tensor);
};
```

## 二、数据搬运

### DataCopyPad
带填充的数据拷贝。

```cpp
// GM → UB
void DataCopyPad(LocalTensor<T>& dst, const GlobalTensor<T>& src,
                 const DataCopyExtParams& copyParams,
                 const DataCopyPadExtParams<T>& padParams);

// UB → GM
void DataCopyPad(GlobalTensor<T>& dst, const LocalTensor<T>& src,
                 const DataCopyExtParams& copyParams);
```

### 参数结构体
```cpp
struct DataCopyExtParams {
    uint32_t burstLen;
    uint32_t srcStride;
    uint32_t dstStride;
    uint32_t repeatTimes;
    uint32_t repeatStride;
};

template <typename T>
struct DataCopyPadExtParams {
    bool isPad;
    uint32_t leftPadding;
    uint32_t rightPadding;
    uint32_t paddingValue;
};
```

## 三、计算操作

### 算术运算
```cpp
void Add(LocalTensor<T>& dst, LocalTensor<T>& src0, LocalTensor<T>& src1, uint32_t count);
void Mul(LocalTensor<T>& dst, LocalTensor<T>& src0, LocalTensor<T>& src1, uint32_t count);
void Sub(LocalTensor<T>& dst, LocalTensor<T>& src0, LocalTensor<T>& src1, uint32_t count);
void Div(LocalTensor<T>& dst, LocalTensor<T>& src0, LocalTensor<T>& src1, uint32_t count);
```

### 标量运算
```cpp
void Muls(LocalTensor<T>& dst, LocalTensor<T>& src, T scalar, uint32_t count);
void Adds(LocalTensor<T>& dst, LocalTensor<T>& src, T scalar, uint32_t count);
```

### 类型转换
```cpp
void Cast(LocalTensor<dst_T>& dst, LocalTensor<src_T>& src, RoundMode roundMode, uint32_t count);
```

RoundMode: `CAST_NONE`, `CAST_RINT`, `CAST_FLOOR`, `CAST_CEIL`, `CAST_ROUND`

## 四、同步机制

### 事件同步
```cpp
// 获取事件ID
event_t eventID = GetTPipePtr()->FetchEventID(HardEvent::MTE2_S);

// 设置标志
SetFlag<HardEvent::MTE2_S>(eventID);

// 等待完成
WaitFlag<HardEvent::MTE2_S>(eventID);
```

### 流水线屏障
```cpp
PipeBarrier<PIPE_V>();  // Vector操作间同步
PipeBarrier<PIPE_MTE2>(); // MTE2流水线同步
PipeBarrier<PIPE_MTE3>(); // MTE3流水线同步
```

### 多核同步
```cpp
AscendC::SyncAll();
```

## 五、工具函数

### TPipe
```cpp
class TPipe {
    void InitBuffer(QueT& que, uint8_t num, uint32_t len);
    TPipe* GetTPipePtr();
    void Destroy();
};
```

### 其他
```cpp
uint32_t GetBlockIdx();           // 获取核索引
GM_ADDR GetUserWorkspace(GM_ADDR workSpace);  // 获取用户workspace
```

## 六、常见问题

### UB 对齐
- 32字节对齐：`(bytes + 31) & ~31`
- 4字节类型元素对齐：`(size + 7) & ~7`

### 同步时机
- `DataCopyPad` GM→UB 后：`PipeMte2ToS()`
- `DataCopyPad` UB→GM 后：`PipeMte3ToS()`
- Vector 操作之间：`PipeBarrier<PIPE_V>()`

### Double Buffer
```cpp
constexpr uint32_t DOUBLE_BUFFER = 2;
pipe.InitBuffer(que, DOUBLE_BUFFER, bufferSize);
// 实际分配 2 * bufferSize
```

## 参考链接

官方文档：https://www.hiascend.com/document/detail/zh/canncommercial/
