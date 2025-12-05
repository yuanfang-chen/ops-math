#include "kernel_operator.h"

constexpr int32_t BUFFER_NUM = 2;  // 双缓冲
constexpr int32_t SLOT_STRIDE = 64 / sizeof(float);

template<typename TYPE_X>class KernelReduceMax {
    using T = TYPE_X;
public:
    __aicore__ inline KernelReduceMax() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR z, GM_ADDR workspace,
                                uint32_t smallCoreDataNum, uint32_t bigCoreDataNum,
                                uint32_t finalBigTileNum, uint32_t finalSmallTileNum,
                                uint32_t tileDataNum, uint32_t smallTailDataNum,
                                uint32_t bigTailDataNum, uint32_t tailBlockNum,
                                uint32_t axes, uint32_t rows, uint32_t cols,
                                uint32_t dataTypeId) 
    {
        ASSERT(AscendC::GetBlockNum() != 0 && "block dim can not be zero!");
        uint32_t coreIdx = AscendC::GetBlockIdx();
        uint32_t globalBufferIndex = bigCoreDataNum * coreIdx;
        this->tileDataNum = tileDataNum;
        this->axes = axes;
        this->rows = rows;
        this->cols = cols;
        this->keyType = dataTypeId;
        
        if (coreIdx < tailBlockNum) {
            this->coreDataNum = bigCoreDataNum;//（单位：元素数）
            this->tileNum = finalBigTileNum;
            this->tailDataNum = bigTailDataNum;
        } else {
            this->coreDataNum = smallCoreDataNum;
            this->tileNum = finalSmallTileNum;
            this->tailDataNum = smallTailDataNum;
            globalBufferIndex -= (bigCoreDataNum - smallCoreDataNum) * (coreIdx - tailBlockNum);
        }

        // --- 安全检查：不要绑定超出输入数据范围的 GM 内存 ---
        uint32_t totalElements = rows * cols; // 输入总元素数
        if (globalBufferIndex >= totalElements) {
            // 没有为该 core 分配到输入数据，绑定空并将 coreDataNum 置 0，避免后面越界访问
            this->coreDataNum = 0;
            xGm.SetGlobalBuffer((__gm__ TYPE_X*)x, 0);
            zGm.SetGlobalBuffer((__gm__ TYPE_X*)z, 0);
        } else {
            uint32_t available = totalElements - globalBufferIndex;
            uint32_t bindLen = (available < this->coreDataNum) ? available : this->coreDataNum;
            // 以元素数为单位绑定 GM（SetGlobalBuffer 的第二个参数为元素数）
            xGm.SetGlobalBuffer((__gm__ TYPE_X*)x + globalBufferIndex, bindLen);
            zGm.SetGlobalBuffer((__gm__ TYPE_X*)z + globalBufferIndex, bindLen);
            // 同步 local 视图的实际可用长度（后续计算全用 coreDataNum）
            this->coreDataNum = bindLen;
        }

        
        // 全局工作区内存绑定（严格按axes分配）
        uint32_t workGmSize = 0;
        if(axes == 0){
            workGmSize = rows * SLOT_STRIDE; // 行归约，每行1个结果
        }else if(axes == 1){
            workGmSize = cols * SLOT_STRIDE; // 列归约，每列1个结果
        }else{
            workGmSize = 1 * SLOT_STRIDE;   // 输入是1维，全局归约，1个结果
        }
        //多核操作时，更新全局缓存以64B为一个整体
        workGm.SetGlobalBuffer((__gm__ float*)workspace , workGmSize);

        // 分配本地缓冲区（双缓冲）
        pipe.InitBuffer(inQueueInput, BUFFER_NUM, this->tileDataNum * sizeof(TYPE_X));
        pipe.InitBuffer(outQueueOutput, BUFFER_NUM, this->tileDataNum * sizeof(TYPE_X));

        // 初始化计算缓冲区
        pipe.InitBuffer(tmpFloat, tileDataNum * sizeof(float));    // 存储类型转换缓冲区
        pipe.InitBuffer(tmpBase, 64 * sizeof(float));             // 存储最终结果
        pipe.InitBuffer(tmpBuffer, 64* sizeof(float));     //原子操作临时缓冲
        if(axes == 1) {
            pipe.InitBuffer(colSum, cols * sizeof(float));
        } else if(axes == 0) {
            pipe.InitBuffer(rowSum, rows * sizeof(float));
        }
        this->GlobalOffset = globalBufferIndex;
        this->blockIdx = AscendC::GetBlockIdx();
        this->blockNum = AscendC::GetBlockNum();

    }

    __aicore__ inline void Process() {
        if (this->axes == 0) {
            ReduceSumAxes0();  // 归约第0轴
        } else if (this->axes == 1) {
            ReduceSumAxes1();  // 归约第1轴
        }else if (this->axes == 2) {
            ReduceSumAxes2();  //输入是1D，归约第1轴
        }
    }

private:
    //输入是1D，归约第1轴
    __aicore__ inline void ReduceSumAxes2(){
    
    const uint32_t loopCount = this->tileNum;
    const uint32_t tileLen = this->tileDataNum;
    const uint32_t lastTileLen = this->tailDataNum;

    // ---------------- 1. 局部累加 ----------------
    AscendC::LocalTensor<float> localSum = tmpBase.Get<float>();
    float initVal = 0.0f;
    localSum.SetValue(0, initVal);  
    // ---------------- 2. 流水线搬入 + 本地计算 ----------------
    for (uint32_t t = 0; t < loopCount; ++t) {
        uint32_t curTileLen = (t == loopCount - 1) ? lastTileLen : tileLen;

        // 2.1 搬入
        CopyIn(t);
        AscendC::LocalTensor<TYPE_X> tileLocal = inQueueInput.DeQue<TYPE_X>();

        // 2.2 half -> float 转换
        AscendC::LocalTensor<float> tileFloat = tmpFloat.Get<float>();
        if (keyType == 1) { // half
            AscendC::Cast(tileFloat, tileLocal, AscendC::RoundMode::CAST_NONE, curTileLen);
        } else { // float
           // float -> float 直接复制
            for (uint32_t i = 0; i < curTileLen; ++i) {
                tileFloat.SetValue(i, tileLocal.GetValue(i));
            }
        }
        // 2.4 累加到局部和
        float tileSum = 0.0f;
        for (uint32_t i = 0; i < curTileLen; ++i) {
            tileSum += tileFloat.GetValue(i);
        }
        localSum.SetValue(0, localSum.GetValue(0) + tileSum);
        
        inQueueInput.FreeTensor(tileLocal);
    }
     // ---------------- 3. 原子加到全局缓冲 ----------------
    AscendC::LocalTensor<float> tmpBuf = tmpBuffer.Get<float>();
    AscendC::Duplicate(tmpBuf, 0.0f, 8);           // 清零
    tmpBuf.SetValue(0, localSum.GetValue(0));      // 只放第一个值

    AscendC::SetAtomicAdd<float>();
    AscendC::DataCopy(workGm[0], tmpBuf, 8);       // 搬 8 个 float (32B 对齐)
    AscendC::SetAtomicNone();
    
    // ---------------- 4. 硬同步 ----------------
    AscendC::DataCacheCleanAndInvalid<float, AscendC::CacheLine::SINGLE_CACHE_LINE, AscendC::DcciDst::CACHELINE_OUT>(workGm[0]);
    AscendC::SyncAll();

     // 5. 所有核读取全局和
    float globalSum = workGm.GetValue(0);

    // ---------------- 6. 将全局和广播到输出（keepdims=true） ----------------
    for (uint32_t t = 0; t < loopCount; ++t) {
        uint32_t curTileLen = (t == loopCount - 1) ? lastTileLen : tileLen;

        CopyIn(t);
        AscendC::LocalTensor<TYPE_X> tileLocal = inQueueInput.DeQue<TYPE_X>();
        AscendC::LocalTensor<TYPE_X> tileOut = outQueueOutput.AllocTensor<TYPE_X>();

        // 元素级归一化
        for (uint32_t i = 0; i < curTileLen; ++i) {
            if(keyType == 1){
                tileOut.SetValue(i, static_cast<TYPE_X>(globalSum));
            }
            else {
                tileOut.SetValue(i, globalSum);
            }
        }
        outQueueOutput.EnQue(tileOut);
        inQueueInput.FreeTensor(tileLocal);
        CopyOut(t);
    }
  }

  // ------------------------------ axes=1,列归约 ------------------------------
    __aicore__ inline void ReduceSumAxes1() {
    const uint32_t colNum = this->cols;
    const uint32_t rowNum = this->rows;
    const uint32_t totalElements = rowNum * colNum;

    const uint32_t tileNum = this->tileNum;
    const uint32_t tileLen = this->tileDataNum;
    const uint32_t lastTileLen = this->tailDataNum;
    const uint32_t globalOffset = this->GlobalOffset;

    // 1. 局部列累加缓冲区 
    AscendC::LocalTensor<float> localSum = colSum.Get<float>();
    for (uint32_t c = 0; c < colNum; ++c) {
        localSum.SetValue(c, 0.0f);
    }

    // ---------------- 2. 流水线：批量搬入 / 本地列求和 ----------------
    for (uint32_t t = 0; t < tileNum; ++t) {
        uint32_t curTileLen = (t == tileNum - 1) ? lastTileLen : tileLen;

        // 2.1 搬入数据
        CopyIn(t);
        AscendC::LocalTensor<TYPE_X> tileLocal = inQueueInput.DeQue<TYPE_X>();
        AscendC::LocalTensor<float> tileFloat = tmpFloat.Get<float>();

        if (keyType == 1) { // half
            AscendC::Cast(tileFloat, tileLocal, AscendC::RoundMode::CAST_NONE, curTileLen);
        } else { // float
            for (uint32_t i = 0; i < curTileLen; ++i) {
                tileFloat.SetValue(i, tileLocal.GetValue(i));
            }
        }

        // 2.3 累加至 localSum
        for (uint32_t i = 0; i < curTileLen; ++i) {
                uint32_t globalIdx = globalOffset + t * tileLen + i;
                if (globalIdx >= totalElements) {  // 验证有效性
                    AscendC::PRINTF("[Core %d] Skip invalid globalIdx %d\n", blockIdx, globalIdx);
                    continue;
                }
                uint32_t rowIdx = globalIdx / colNum;
                uint32_t colIdx = globalIdx % colNum;
              
                if (colIdx < colNum) {  // 再次确认边界
                    float prev = localSum.GetValue(colIdx);
                    localSum.SetValue(colIdx, prev + tileFloat.GetValue(i));
                }
            }
       
        inQueueInput.FreeTensor(tileLocal);
    }

    // ---------------- 3. 原子加到全局 workGm ----------------
    AscendC::LocalTensor<float> tmpBuf = tmpBuffer.Get<float>();
    AscendC::SetAtomicAdd<float>();
    for (uint32_t c = 0; c < colNum; ++c) {
        uint32_t index = c * SLOT_STRIDE;
        AscendC::Duplicate(tmpBuf, 0.0f, SLOT_STRIDE);
        tmpBuf.SetValue(0, localSum.GetValue(c));

        AscendC::DataCopy(workGm[index], tmpBuf, 8);  // 写入到独立槽位
    }
    AscendC::SetAtomicNone();
    //.---------------- 4. 硬同步 ----------------
    AscendC::SyncAll();

    //5. 列和结果广播到输出（keepdims=true）
    for (uint32_t t = 0; t < tileNum; ++t) {
        uint32_t curTileLen = (t == tileNum - 1) ? lastTileLen : tileLen;

        // 7.1 搬入数据
        CopyIn(t);
        AscendC::LocalTensor<TYPE_X> tileLocal = inQueueInput.DeQue<TYPE_X>();
        AscendC::LocalTensor<TYPE_X> tileOut = outQueueOutput.AllocTensor<TYPE_X>();

        // 7.2 归一化
        for (uint32_t i = 0; i < curTileLen; ++i) {
            uint32_t globalIdx = globalOffset + t * tileLen + i;
            if (globalIdx >= totalElements) {
                tileOut.SetValue(i, static_cast<TYPE_X>(0.0f));
                continue;
            }
            uint32_t colIdx =  globalIdx % colNum;
            float colSum = workGm.GetValue(colIdx * SLOT_STRIDE);
            
            if(this->keyType == 1){
              float val = static_cast<float>(tileLocal.GetValue(i));
              tileOut.SetValue(i, static_cast<TYPE_X>(val));
            }
            else {
              float val = tileLocal.GetValue(i);
              tileOut.SetValue(i, val);
            }
            
        }

        // 7.3 搬出结果
        outQueueOutput.EnQue(tileOut);
        inQueueInput.FreeTensor(tileLocal);
        CopyOut(t);
    }
}

  // ------------------------------ 归约第0轴 ------------------------------
    __aicore__ inline void ReduceSumAxes0() {
    const uint32_t colNum = this->cols;
    const uint32_t rowNum = this->rows;
    const uint32_t totalElements = rowNum * colNum;

    const uint32_t tileNum = this->tileNum;
    const uint32_t tileLen = this->tileDataNum;
    const uint32_t lastTileLen = this->tailDataNum;
    const uint32_t globalOffset = this->GlobalOffset;

    // ---------------- 1. 局部行累加缓冲区 ----------------
    AscendC::LocalTensor<float> localRowSum = rowSum.Get<float>();
    for (uint32_t r = 0; r < rowNum; ++r) {
        localRowSum.SetValue(r, 0.0f);
    }

    // ---------------- 2. 流水线：批量搬入 / 本地计算 ----------------
    for (uint32_t t = 0; t < tileNum; ++t) {
        uint32_t curTileLen = (t == tileNum - 1) ? lastTileLen : tileLen;

        // 2.1 搬入数据
        CopyIn(t);
        AscendC::LocalTensor<TYPE_X> tileLocal = inQueueInput.DeQue<TYPE_X>();
        AscendC::LocalTensor<float> tileFloat = tmpFloat.Get<float>();
        if (keyType == 1) { // half
            AscendC::Cast(tileFloat, tileLocal, AscendC::RoundMode::CAST_NONE, curTileLen);
        } else { // float
            for (uint32_t i = 0; i < curTileLen; ++i) {
                tileFloat.SetValue(i, tileLocal.GetValue(i));
            }
        }
        // 按行累加
        for (uint32_t i = 0; i < curTileLen; ++i) {
                uint32_t globalIdx = globalOffset + t * tileLen + i;
                uint32_t rowIdx = globalIdx / colNum;
                if (rowIdx < rowNum) {  // 再次确认边界
                    localRowSum.SetValue(rowIdx, localRowSum.GetValue(rowIdx) + tileFloat.GetValue(i));
                }
            }
       
        inQueueInput.FreeTensor(tileLocal);
    }

    // ---------------- 3. 原子加到全局 workGm ----------------
    AscendC::LocalTensor<float> tmpBuf = tmpBuffer.Get<float>();
    AscendC::SetAtomicAdd<float>();
    for (uint32_t r = 0; r < rowNum; ++r) {
        uint32_t index = r * SLOT_STRIDE;
        AscendC::Duplicate(tmpBuf, 0.0f, 8);
        tmpBuf.SetValue(0, localRowSum.GetValue(r));

        AscendC::DataCopy(workGm[index], tmpBuf, 8);  // 写入到独立槽位
    }
    AscendC::SetAtomicNone();
    //.---------------- 4. 硬同步 ----------------
    AscendC::SyncAll();

    // ---------------- 7. 归一化输出（流水线搬入 / 搬出） ----------------
    for (uint32_t t = 0; t < tileNum; ++t) {
        uint32_t curTileLen = (t == tileNum - 1) ? lastTileLen : tileLen;

        // 7.1 搬入数据
        CopyIn(t);
        AscendC::LocalTensor<TYPE_X> tileLocal = inQueueInput.DeQue<TYPE_X>();
        AscendC::LocalTensor<TYPE_X> tileOut = outQueueOutput.AllocTensor<TYPE_X>();

        for (uint32_t i = 0; i < curTileLen; ++i) {
            uint32_t globalIdx = globalOffset + t * tileLen + i;
            if (globalIdx >= totalElements) {
                tileOut.SetValue(i, static_cast<TYPE_X>(0.0f));
                continue;
            }
            uint32_t rowIdx = globalIdx / colNum;
            float rowSum = workGm.GetValue(rowIdx * SLOT_STRIDE);
            if(this->keyType == 1){
              float val = static_cast<float>(tileLocal.GetValue(i));
              tileOut.SetValue(i, static_cast<TYPE_X>(val));
            }
            else {
              float val = tileLocal.GetValue(i);
              tileOut.SetValue(i, val );
            }
            
        }

        // 7.3 搬出结果
        outQueueOutput.EnQue(tileOut);
        inQueueInput.FreeTensor(tileLocal);
        CopyOut(t);
    }
}

    __aicore__ inline void CopyIn(int32_t progress) {
        uint32_t curTileLen = (progress == tileNum - 1) ? tailDataNum : tileDataNum;
        AscendC::LocalTensor<TYPE_X> xLocal = inQueueInput.AllocTensor<TYPE_X>();
        // 使用当前分块的实际长度curTileLen，而非未初始化的processDataNum
        AscendC::DataCopy(xLocal, xGm[progress * this->tileDataNum], curTileLen);
        inQueueInput.EnQue(xLocal);
    }

    __aicore__ inline void CopyOut(int32_t progress) {
        uint32_t curTileLen = (progress == tileNum - 1) ? tailDataNum : tileDataNum;
        AscendC::LocalTensor<TYPE_X> zLocal = outQueueOutput.DeQue<TYPE_X>();
        AscendC::DataCopy(zGm[progress *  this->tileDataNum], zLocal, curTileLen);
        outQueueOutput.FreeTensor(zLocal);
    }

private:
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> inQueueInput;
    AscendC::TQue<AscendC::QuePosition::VECOUT, BUFFER_NUM> outQueueOutput;


    AscendC::GlobalTensor<TYPE_X> xGm;
    AscendC::GlobalTensor<TYPE_X> zGm;
    AscendC::GlobalTensor<float> workGm;      // 多核同步缓冲区（存储局部和/全局和）

    //  片上计算缓冲区（VECCALC）
    AscendC::TBuf<AscendC::TPosition::VECCALC> sumBuf;        // 求和缓冲区
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpFloat;     // 类型转换缓冲区
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpBase;     // 基础计算缓冲区
    AscendC::TBuf<AscendC::TPosition::VECCALC> rowSum;      // 行求和缓冲区
    AscendC::TBuf<AscendC::TPosition::VECCALC> colSum;      // 列求和缓冲区 
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpBuffer;//临时搬运区

    uint32_t blockIdx;      // 当前核索引（0~blockNum-1）
    uint32_t blockNum;      // 总核数
    uint32_t GlobalOffset;

    uint32_t coreDataNum;
    uint32_t tileNum;
    uint32_t tileDataNum;
    uint32_t tailDataNum;

    uint32_t keyType;
    uint32_t axes;
    uint32_t rows;
    uint32_t cols;
};