# Small-Axis Batched Segmented Radix Design

## Background

Current sort performance is poor when the sort axis length `N` is very small, especially for cases such as `N = 2`. The root cause is not the arithmetic work of sorting itself, but the high fixed overhead of the current row-by-row implementation.

Implementation review note:

- before submitting changes for this schedule, also review `math/sort/docs/ascendc_kernel_tiling_checklist.md`
- use that checklist to verify UB budgeting, buffer reuse, synchronization, registration scope, and design-doc/code alignment

This design proposes a new optimization path for small sort axes:

- process many rows together in one kernel batch
- keep each row as an independent segment
- use radix sort internally for all supported dtypes
- avoid inter-core synchronization
- avoid relying on `AscendC::Sort` as the main sorting primitive

This document focuses on an implementation path that can be built incrementally.

## Scope

This path targets:

- small sort axis lengths, such as `N <= 16` or `N <= 32`
- batched row sorting where the sort axis is already guaranteed to be the last dimension by the upper-level entry path
- stable sorting semantics
- integer dtypes as the first practical focus of this schedule

This path does not attempt to replace all existing sort schedules. It is a dedicated optimization path for small-axis scenarios.

## Problem Statement

For input logically viewed as:

```text
[B, N]
```

where:

- `B` is the number of rows, also the number of segments
- `N` is the sort axis length

the current row-by-row approach has two weaknesses when `N` is small:

- useful compute per row is extremely small
- fixed setup, queue, and control overhead are paid for every row

The goal is to replace this with a batched segmented radix path that handles many rows together in one core.

## Current Performance Baseline

This design is motivated by the observed weakness of the current small-axis path, especially when `N` is very small.

Known qualitative baseline:

- current row-by-row small-axis sorting may be slower than CPU for very small `N`
- `N = 2` is a representative worst case
- the main issue is high fixed overhead rather than insufficient arithmetic throughput

Before enabling the new schedule by default, quantitative baseline data should be collected for at least:

- `N = 2, 4, 8, 16`
- small, medium, and large `B`
- representative integer dtypes such as `int8`, `int16`, `int32`, and `int64`

Recommended baseline metrics:

- end-to-end kernel time
- effective throughput in elements per second
- speedup versus current AiCore path
- speedup versus CPU reference path in the worst small-axis cases

This baseline is required to validate both schedule selection threshold and tuning direction.

## High-Level Idea

The new path treats the input as `B` independent segments of equal length `N`.

Instead of sorting one row at a time, each core processes `S` complete segments together:

- one core owns one batch of `S` segments
- each segment remains independent during all radix passes
- all histogram, prefix, and scatter operations are segment-local and core-local

This is called small-axis batched segmented radix.

### Intuition

For example, with `B = 4`, `N = 2`:

```text
segment 0: [7, 1]
segment 1: [3, 5]
segment 2: [2, 2]
segment 3: [9, 4]
```

The proposed algorithm does not globally mix these rows and sort them all together. Instead, one core processes multiple segments in one batch, but every segment keeps its own boundary.

Each radix pass is performed for many segments at once, while every segment is still sorted independently.

## Why Not Use `AscendC::Sort`

This path should not use `AscendC::Sort` as the main sorting primitive.

Reasons:

- `AscendC::Sort` is a good primitive for single-block or single-segment sorting, but this optimization requires many-segment batched processing
- `AscendC::Sort` introduces additional temporary UB requirements through `tmpUbSize`
- reducing UB pressure is important because the batch size `S` directly controls amortization and parallel efficiency
- the intended implementation is a true segmented radix pipeline, not repeated local sort invocations wrapped by outer control logic

We should still reuse:

- existing radix key transform rules
- existing dtype ordering semantics
- existing tiling budgeting style

But the main sorting loop should be implemented directly.

## Workspace Policy

The proposed small-axis batched segmented radix path is designed to avoid algorithmic dependence on GM workspace.

Initial design decision:

- the sorting pipeline should be fully UB-local inside each core
- no global histogram workspace is required
- no inter-core coordination workspace is required
- no `AscendC::Sort` temporary workspace is required for the main path

This means the first implementation should target:

```text
workspaceSize = 0
```

for this schedule branch.

If later performance tuning introduces optional workspace-assisted variants, they should be treated as a separate optimization stage rather than part of the first implementation.

Therefore the current design assumes:

- correctness path: no workspace
- performance-tuned future variant: workspace optional, not required

## Why Inter-Core Synchronization Is Not Needed

The design principle is:

```text
one segment is always fully owned by one core
```

As long as this rule is preserved:

- no segment is split across cores
- no global histogram is required
- no inter-core prefix accumulation is required
- no lookback or ready-flag mechanism is required

Only normal intra-core pipeline synchronization is needed.

This is one of the main differences from the existing large-axis radix pipeline.

## Data Model

Within one core, one batch contains `S` segments, each of length `N`.

Logical layout inside UB (ping-pong doubled for sorting):

```text
valuesPing[S][N], valuesPong[S][N]
keysPing[S][N],   keysPong[S][N]
idxPing[S][N],    idxPong[S][N]
bucketState[S][bucketNum]
```

Where:

- `values` stores payload values (ping-pong pair)
- `keys` stores radix-sortable transformed keys (ping-pong pair)
- `idx` stores internal local indices `0..N-1` as `uint16` (ping-pong pair)
- `bucketState` stores histogram and prefix state per segment

During writeback, output index conversion uses one of two strategies:

- if `sizeof(T) == sizeof(OUT_IDX_T)` and row stride is compatible, an idle pong buffer may be reused as scratch
- otherwise, a dedicated `idxOut` buffer is required and must be included in the UB model

### Internal Index Type

Internal indices do not need to match the final output dtype.

For small-axis sorting:

- internal index can be stored as `uint16`
- final output index can be converted during writeback
- scratch reuse is only valid when size and stride invariants hold
- otherwise use a dedicated output-index scratch buffer

This keeps the sorting path compact while still allowing a safe fallback when dtype sizes differ.

## Stable Sorting Guarantee

The algorithm is stable by construction if every radix pass uses stable scatter.

That means:

- elements in the same bucket are emitted in the original scan order
- equal elements preserve relative order after every pass
- the final result is stable after all passes complete

No extra stability repair step is needed.

## Dtype Strategy

Value type and key type should be separated. The current implementation focus is integer input with output index `int32`.

Suggested mapping:

- `bool` -> key type `uint8`
- `uint8`, `int8` -> key type `uint8`
- `uint16`, `int16` -> key type `uint16`
- `uint32`, `int32` -> key type `uint32`
- `uint64`, `int64` -> key type `uint64`

Current phase-one transform rules:

- unsigned integers keep natural bit ordering
- signed integers flip sign bit appropriately
- descending order is implemented by reversing the transformed key space

If floating-point support is reintroduced later, its twiddle rule must remain identical to the existing radix semantics rather than being redefined independently.

## Descending Order Strategy

Descending order should be handled through key transform rather than by changing the main radix pipeline.

Recommended approach:

- keep one stable ascending radix implementation
- map descending keys into reversed sortable key space during transform

This avoids duplicating histogram, prefix, and scatter logic.

## Algorithm Phases

For one batch of `S` segments:

1. load values for `S` segments into UB
2. initialize local indices `0..N-1`
3. transform values into radix keys
4. for each radix pass:
   - compute segmented histogram
   - compute segmented prefix
   - stable scatter into pong buffers
   - swap ping and pong buffers
5. write sorted values and indices back to GM

## Per-Pass Details

### 1. Segmented Histogram

For each segment independently:

- read the current radix digit of all `N` keys
- accumulate counts into that segment's bucket table

If radix width is `r` bits, then bucket count is:

```text
R = 2^r
```

### 2. Segmented Prefix

For each segment independently:

- convert its histogram to exclusive prefix positions
- these positions define the write offsets for the current pass

### 3. Stable Segmented Scatter

For each segment independently:

- scan elements in original order
- look up target bucket offset
- write key, value, and index into pong buffer
- increment bucket offset

Because scan order is preserved, the pass is stable.

### 4. Ping-Pong Swap

After scatter:

- swap input and output buffers
- clear bucket state for the next pass

## UB Budgeting

UB must be budgeted conservatively.

Even though this path does not use `AscendC::Sort` as the main primitive, the budgeting style should remain conservative and aligned with the current sort tiling approach.

The effective UB budget should reserve:

- SIMT reserve if required by implementation or platform convention
- extra safety reserve for queues, events, and internal temporaries

This reserve policy must stay aligned with the current sort implementation rather than using an entirely new budgeting convention.

Suggested effective UB:

```text
usableUb = totalUb - simtReserve - reserveUb
```

Recommended first-version reserve choice:

```text
reserveUb = UB_CONST_INT32
```

This keeps the new path aligned with the current sort tiling convention.

Where:

- `simtReserve = 32KB`
- `reserveUb` should align with the existing fixed UB reserve strategy already used in current sort tiling

Recommended initial alignment with current code:

- for the current integer + `int32` output-index path, use at least `UB_CONST_INT32 = 4096`

Because the new path uses internal local indices instead of final output-width indices during sorting, this value should still be treated as a conservative lower bound. The final reserve formula must be verified against real UB buffer allocation in kernel code.

These values can be revisited after implementation stabilizes.

### Main UB Components Per Segment

For radix width `R`, with ping-pong buffers:

```text
bytesPerSeg =
    2 * alignRow(N, keyBytes)
    + 2 * alignRow(N, valueBytes)
    + 2 * alignRow(N, localIndexBytes)
    + maybeIdxOutRow(N, outputIndexBytes)
    + 1 * alignRow(R, bucketCounterBytes)
```

Where `alignRow(count, elemBytes) = align_up(count * elemBytes, blockUbSize)`.

Where:

- `maybeIdxOutRow(...) = 0` when output-index conversion reuses an idle pong buffer safely
- `maybeIdxOutRow(...) = alignRow(N, outputIndexBytes)` when a dedicated `idxOut` scratch buffer is required

Note: each row is aligned to `blockUbSize` (typically 32 bytes) because kernel buffer allocation requires aligned strides.

Recommended initial choices:

- `localIndexBytes = 2`
- `bucketCounterBytes = 2`

And the batch upper bound from UB is:

```text
S_ub_max = floor(usableUb / bytesPerSeg)
```

### Example for `N = 16`

Worst-case estimate for all-dtype support with:

- `keyBytes = 8`
- `valueBytes = 8`
- `localIndexBytes = 2`
- radix width `r = 8`, so `R = 256`
- `bucketCounterBytes = 2`
- `blockUbSize = 32`

Then (assuming 32-byte row alignment):

```text
keyRow      = align_up(16 * 8, 32) = 128
valueRow    = align_up(16 * 8, 32) = 128
idxRow      = align_up(16 * 2, 32) = 32
bucketRow   = align_up(256 * 2, 32) = 512

bytesPerSeg = 2 * (128 + 128 + 32) + 512
            = 576 + 512
            = 1088 bytes
```

This gives the UB-driven upper bound for `S` after reserves are deducted. For the current integer + `int32` implementation, use the branch that matches the real kernel buffer layout.

## Choosing `S`

`S` must satisfy two constraints:

1. UB capacity
2. enough total batches to use the available cores well

### Constraint 1: UB Limit

```text
S_ub_max = floor(usableUb / bytesPerSeg)
```

### Constraint 2: Parallelism Limit

If `S` is too large, the total number of batches becomes too small, and not enough cores are used.

Let:

- `B` be total number of segments
- `maxCoreNum` be platform core count
- `alpha` be desired batch multiplier for parallelism, initial recommendation `alpha = 1`

Then:

```text
S_parallel_max = floor(B / (alpha * maxCoreNum))
```

### Final Selection

```text
S = min(S_ub_max, S_parallel_max)
S = max(S, 1)
S = align_down(S, S_align)
```

Where `S_align` may initially be `8` or `16`.

This ensures:

- UB is respected
- `S` does not become so large that parallelism collapses when `B` is moderate

## Choosing `blockDim`

Once `S` is known:

```text
batchNum = ceil(B / S)
blockDim = min(maxCoreNum, batchNum)
```

Each core processes batches by striding over batch index:

```text
for batch = blockIdx; batch < batchNum; batch += blockDim
```

This gives the desired behavior:

- when `B` is large, all cores are naturally used
- when `B` is small, we do not force a bad `S` just to artificially use every core

## Recommended Initial Threshold

First implementation should use a conservative threshold, for example:

- `N <= 16`

Possible later extension:

- `N <= 32`

Initial implementation should prioritize correctness and controllable complexity over broad coverage.

## Integration Plan

### New Schedule

Add a new schedule branch, for example `schId = 5`, dedicated to small-axis batched segmented radix.

### Host Tiling Changes

Suggested additions in `math/sort/op_host/arch35/sort_tiling_arch35.cpp`:

- add `IsSmallAxisBatchedRadix(...)`
- add `GetSmallAxisBatchedRadix(...)`
- insert the new schedule decision into existing branch selection

This schedule should only be selected when:

- the input already satisfies last-dim sorting assumptions through the upper-level entry path
- `N` is within the configured small-axis range
- current dtype is supported by the key-transform mapping

### Kernel Registration

Suggested addition in `math/sort/op_kernel/sort_apt.cpp`:

- add new `schId` dispatch
- map dtype combinations to the new kernel template

### New Kernel File

Suggested new file:

- `math/sort/op_kernel/arch35/sort_radix_small_axis_batched.h`

## Suggested Tiling Parameters

The new schedule needs at least:

- `N`
- `S`
- `batchNum`
- `blockDim`
- radix width
- radix pass count
- bucket count
- key byte width
- value byte width

To minimize the first patch size, existing `keyParams0..5` can be reused before introducing a dedicated tiling struct.

## Host Tiling Design

This section refines the host-side tiling plan so that the first implementation can reuse the existing tiling infrastructure with minimal structural changes.

### Schedule Entry Conditions

The small-axis batched segmented radix schedule should be selected only when all of the following hold:

- sort axis length `N` is within the configured small-axis threshold
- dtype is supported by key transform mapping
- the general sort path has already guaranteed last-dimension sorting semantics
- the current shape is large enough along batch dimension to benefit from batched processing

Suggested first-version condition:

```text
N <= 16
```

Suggested corresponding constant:

```cpp
constexpr uint32_t SMALL_AXIS_THRESHOLD = 16;
```

Suggested later condition:

```text
N <= 32
```

The schedule should not be selected when the total row count `B` is too small to benefit from batching.

Suggested qualitative conditions for the first implementation:

- `B > 1`
- `N <= SMALL_AXIS_THRESHOLD`
- `S_ub_max >= 1`
- predicted `batchNum >= 1`
- predicted batching result should not obviously underutilize the machine for moderate `B`

In other words, the schedule-entry function should not simply test `B > 1`. It must also consider whether the estimated batching result is meaningful.

### New Schedule ID

Suggested new schedule id:

```text
schId = 5
```

This keeps the new path fully isolated from the current merge/radix branches.

### Required Tiling Inputs

The host tiling logic needs to derive:

- `B`: total segment count, equal to `unsortedDimNum`
- `N`: segment length, equal to `lastAxisNum`
- `valueBytes`: original dtype size
- `keyBytes`: radix key size derived from dtype
- `localIndexBytes`: fixed internal index width, initial recommendation `2`
- `bucketCounterBytes`: initial recommendation `2`
- `radixBits`
- `bucketNum = 1 << radixBits`
- `passCount = ceil(keyBits / radixBits)`
- `usableUb`
- `S`
- `batchNum`
- `blockDim`

### Recommended Initial Constants

For the first implementation, use fixed conservative constants:

- `radixBits = 8`
- `bucketNum = 256`
- `localIndexBytes = 2`
- `bucketCounterBytes = 2`
- `simtReserve = 32KB`
- `reserveUb = UB_CONST_INT32`

This keeps the first version simple. Later tuning can introduce a 4-bit radix variant.

### Key Width Derivation

Suggested host-side key width derivation:

- `bool`, `uint8`, `int8` -> `keyBytes = 1`
- `uint16`, `int16` -> `keyBytes = 2`
- `uint32`, `int32` -> `keyBytes = 4`
- `uint64`, `int64` -> `keyBytes = 8`

Suggested key bit width:

```text
keyBits = keyBytes * 8
passCount = ceil(keyBits / radixBits)
```

### UB Budget Formula

Suggested effective UB:

```text
usableUb = totalUb - simtReserve - reserveUb
```

Per-segment estimate:

```text
bytesPerSeg =
    2 * alignRow(N, keyBytes)
    + 2 * alignRow(N, valueBytes)
    + 2 * alignRow(N, localIndexBytes)
    + maybeIdxOutRow(N, outputIndexBytes)
    + 1 * alignRow(bucketNum, bucketCounterBytes)
```

Where `alignRow(count, elemBytes) = align_up(count * elemBytes, blockUbSize)`.

The first three ping-pong terms cover:

- keys
- values
- internal local indices

The optional output-index term covers a dedicated `idxOut` scratch buffer when `valuePong` cannot be reused safely.

The last term covers one histogram/prefix buffer reused in place.

In the current integer + `int32` implementation, host tiling must follow the real kernel layout:

- if `sizeof(T) == sizeof(OUT_IDX_T)` and row stride is compatible, `valuePong` may be reused
- otherwise `idxOut` must be budgeted explicitly

UB upper bound:

```text
S_ub_max = floor(usableUb / bytesPerSeg)
```

### Parallelism Constraint

To avoid selecting an `S` that is too large and collapses batch count, define:

```text
S_parallel_max = floor(B / (alpha * maxCoreNum))
```

Recommended initial value:

```text
alpha = 1
```

Meaning:

- try to keep at least one batch available per core

Later tuning may use `alpha = 2` if more batch-level flexibility is needed.

The first implementation should not use `alpha < 1`. Reducing `alpha` below 1 would intentionally reduce batch count pressure and may make `S` too large in moderate-`B` scenarios.

### Final `S` Selection

Suggested logic:

```text
S = min(S_ub_max, S_parallel_max)
S = max(S, 1)
S = align_down(S, 8)
if S == 0: S = 1
```

Alignment to 8 is only a starting recommendation. It can be revisited after the first implementation.

### Lower Bound for `S`

`S` should also have a practical lower bound to avoid collapsing to an overly small batch size when `B` is only slightly larger than `maxCoreNum`.

Suggested first-version rule:

```text
S_candidate = min(S_ub_max, S_parallel_max)
S_candidate = max(S_candidate, S_min)
S = min(S_candidate, S_ub_max)
S = align_down(S, 8)
if S == 0: S = 1
```

Suggested initial value:

```text
S_min = 8
```

This lower bound is only valid if UB still allows it. UB safety always has higher priority.

### `batchNum` and `blockDim`

Once `S` is fixed:

```text
batchNum = ceil(B / S)
blockDim = min(maxCoreNum, batchNum)
```

Suggested kernel traversal:

```text
for batch = blockIdx; batch < batchNum; batch += blockDim
```

This means:

- when `B` is large, all cores are naturally used
- when `B` is moderate, we do not shrink `S` more than necessary

### Recommended `keyParams` Mapping

To avoid growing the first patch too much, the new schedule can reuse `keyParams0..5` as follows.

Suggested mapping:

- `keyParams0` -> batch size `S`
- `keyParams1` -> `batchNum`
- `keyParams2` -> `bucketNum`
- `keyParams3` -> `passCount`
- `keyParams4` -> `radixBits`
- `keyParams5` -> `keyBytes`

Existing common fields can continue to carry:

- `numTileDataSize` -> `N`
- `unsortedDimNum` -> `B`
- `lastAxisNum` -> `N`
- `coreNumNeed` or equivalent block setting -> `blockDim`

Because `numTileDataSize` currently already represents the tile-sized unit in many branches, using it for `N` in this schedule is acceptable for the first implementation.

### Alternative Tiling Mapping

If later readability becomes an issue, introduce a dedicated small-axis tiling struct. Suggested dedicated fields:

- `segmentLen`
- `segmentsPerBatch`
- `batchNum`
- `bucketNum`
- `radixBits`
- `passCount`
- `keyBytes`
- `valueBytes`
- `localIndexBytes`

The first version should still prefer the lighter `keyParams` reuse strategy.

### Suggested Host Helper Functions

Recommended host-side helper decomposition:

- `bool IsSmallAxisBatchedRadix(const SortTileInfo &info)`
- `uint32_t GetSmallAxisKeyBytes(ge::DataType dt)`
- `uint32_t GetSmallAxisPassCount(uint32_t keyBytes, uint32_t radixBits)`
- `uint32_t ComputeSmallAxisBytesPerSeg(const SortTileInfo &info, uint32_t keyBytes, uint32_t radixBits)`
- `uint32_t ComputeSmallAxisBatchSize(const SortTileInfo &info, ...)`
- `void GetSmallAxisBatchedRadix(gert::TilingContext *context, SortTileInfo &info)`

### Suggested Host Pseudocode

```cpp
bool IsSmallAxisBatchedRadix(const SortTileInfo &info) {
    if (info.sortAxisNum <= 0) {
        return false;
    }
    if (info.sortAxisNum > SMALL_AXIS_THRESHOLD) {
        return false;
    }
    if (!IsSupportedForSmallAxis(info.dataType)) {
        return false;
    }
    if (info.unSortDimNum <= 1) {
        return false;
    }
    return true;
}

void GetSmallAxisBatchedRadix(gert::TilingContext *context, SortTileInfo &info) {
    uint32_t radixBits = 8;
    uint32_t bucketNum = 1U << radixBits;
    uint32_t localIndexBytes = 2;
    uint32_t bucketCounterBytes = 2;
    uint32_t keyBytes = GetSmallAxisKeyBytes(info.dataType);
    uint32_t keyBits = keyBytes * 8;
    uint32_t passCount = CeilDiv(keyBits, radixBits);

    uint32_t reserveUb = UB_CONST_INT32;  // Current path only supports int32 output index
    uint32_t usableUb = info.ubSize - SIMT_UB - reserveUb;
    // Each row is aligned to blockUbSize; use ComputeSmallAxisBytesPerSeg in real code.
    // Must account for the real kernel buffer layout, including idxOutBuf when scratch reuse is not valid.
    uint32_t bytesPerSeg = ComputeSmallAxisBytesPerSeg(info, keyBytes, bucketNum);

    uint32_t sUbMax = usableUb / bytesPerSeg;
    uint32_t alpha = 1;
    uint32_t sParallelMax = static_cast<uint32_t>(std::max<int64_t>(
        1, info.unSortDimNum / std::max<int32_t>(1, alpha * info.maxCoreNum)));
    uint32_t sMin = 8;
    uint32_t S = std::min(sUbMax, sParallelMax);
    S = std::max(S, sMin);
    S = std::min(S, sUbMax);
    S = std::max<uint32_t>(1, AlignDown(S, 8));

    uint32_t batchNum = CeilDiv(info.unSortDimNum, static_cast<int64_t>(S));
    uint32_t blockDim = std::min(info.maxCoreNum, batchNum);

    info.numTileDataSize = static_cast<uint32_t>(info.sortAxisNum);
    info.keyParams0 = S;
    info.keyParams1 = batchNum;
    info.keyParams2 = bucketNum;
    info.keyParams3 = passCount;
    info.keyParams4 = radixBits;
    info.keyParams5 = keyBytes;
    info.coreNumNeed = blockDim;
    info.lastDimNeedCore = blockDim;
    info.lastDimTileNum = 1;
    info.unsortedDimParallel = blockDim;
    info.sortLoopTimes = batchNum;
}
```

The pseudocode above is intentionally simple. The final implementation should still use the repository's common helpers and integer-safe utilities.

In the real implementation, `IsSmallAxisBatchedRadix(...)` should either:

- fully compute the estimated `S` and `batchNum`, or
- call a shared estimator helper used by both the predicate and the final tiling function

to avoid duplicated or inconsistent selection logic.

## Kernel Design

This section turns the algorithm into an implementation-oriented kernel skeleton.

### Kernel Responsibilities

For one launch of the small-axis schedule, the kernel should:

- iterate over batches assigned to the current core
- load up to `S` segments of length `N`
- initialize local indices
- transform values into sortable radix keys
- perform `passCount` stable radix passes
- write back sorted values and indices

### Recommended Kernel Template Shape

Suggested template dimensions:

- value type `T`
- key type `KT`
- output index type `OUT_IDX_T`
- descending flag as compile-time boolean if convenient

Suggested class shape:

```cpp
template <typename T, typename KT, typename OUT_IDX_T, bool IsDescend>
class SortRadixSmallAxisBatched {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR idx, GM_ADDR workspace,
        const SortRegBaseTilingData *tilingData, TPipe *pipe);
    __aicore__ inline void Process();

private:
    __aicore__ inline void LoadBatch(int64_t batchId, uint32_t validSegs);
    __aicore__ inline void InitLocalIndices(uint32_t validSegs);
    __aicore__ inline void TransformKeys(uint32_t validSegs);
    __aicore__ inline void DoOnePass(uint32_t passId, uint32_t validSegs);
    __aicore__ inline void BuildSegmentedHistogram(uint32_t passId, uint32_t validSegs);
    __aicore__ inline void BuildSegmentedPrefix(uint32_t validSegs);
    __aicore__ inline void StableSegmentedScatter(uint32_t passId, uint32_t validSegs);
    __aicore__ inline void StoreBatch(int64_t batchId, uint32_t validSegs);
    __aicore__ inline uint32_t ComputeValidSegs(uint32_t batchId, uint32_t batchSize, int64_t totalSegs);
    __aicore__ inline uint32_t ExtractDigit(KT key, uint32_t passId);
    __aicore__ inline KT MakeSortableKey(T value);
};
```

### Core Batch Traversal

Each core should process batches using stride traversal:

```cpp
for (uint32_t batchId = blockIdx; batchId < batchNum; batchId += blockDim) {
    uint32_t validSegs = GetValidSegs(batchId);
    LoadBatch(batchId, validSegs);
    InitLocalIndices(validSegs);
    TransformKeys(validSegs);
    for (uint32_t passId = 0; passId < passCount; ++passId) {
        DoOnePass(passId, validSegs);
    }
    StoreBatch(batchId, validSegs);
}
```

`validSegs` is needed because the last batch may be partial.

### `ComputeValidSegs` Definition

`ComputeValidSegs` is the helper that calculates how many segments are active in the current batch.

Suggested definition:

```cpp
__aicore__ inline uint32_t ComputeValidSegs(uint32_t batchId, uint32_t batchSize, int64_t totalSegs) {
    int64_t segStart = static_cast<int64_t>(batchId) * batchSize;
    int64_t segRemain = totalSegs - segStart;
    if (segRemain <= 0) {
        return 0;
    }
    if (segRemain >= static_cast<int64_t>(batchSize)) {
        return batchSize;
    }
    return static_cast<uint32_t>(segRemain);
}
```

Equivalent compact form:

```cpp
validSegs = min(batchSize, max(0, totalSegs - batchId * batchSize))
```

This helper is required because the last batch may contain fewer than `S` segments.

### UB Layout and Alignment

The first implementation should use segment-major layout, also described as row-major in the logical `[S][N]` view.

Recommended logical organization:

```text
valuesPing[seg][elem]
valuesPong[seg][elem]
keysPing[seg][elem]
keysPong[seg][elem]
idxPing[seg][elem]
idxPong[seg][elem]
bucketState[seg][bucket]
```

Reasons:

- matches the conceptual segment batching model
- simplifies per-segment histogram, prefix, and scatter loops
- makes partial-tail handling straightforward

Alignment guidance:

- each segment row should be aligned to the UB block size where practical
- batch buffers may use padded stride if this simplifies `DataCopy` and local addressing
- bucket rows should also be block-aligned if that reduces address arithmetic complexity

Suggested padded stride concept:

```text
segmentStrideElems = align_up(N, blockAlignElems)
bucketStrideElems = align_up(bucketNum, bucketAlignElems)
```

The first implementation may choose between:

- exact packed layout, minimizing UB usage, or
- padded row layout, simplifying implementation and addressing

Recommendation for phase 1:

- use simple row-major padded layout if the UB budget still allows the chosen `S`
- if UB becomes too tight for 64-bit dtypes, revisit padding policy selectively

### UB Layout Recommendation

Recommended first-version UB layout:

- `keysPing[S][N]`
- `keysPong[S][N]`
- `valuesPing[S][N]`
- `valuesPong[S][N]` (also reused as output index scratch during writeback)
- `idxPing[S][N]` (internal `uint16` indices)
- `idxPong[S][N]` (internal `uint16` indices)
- `bucketState[S][bucketNum]`

Initial recommendation:

- one bucket state buffer reused for histogram and then converted in place to prefix state
- no extra workspace buffer for batch output beyond ping-pong arrays

### Load Phase

`LoadBatch` loads `validSegs * N` values from GM into `valuesPing`.

Recommended first version:

- read values only
- build internal indices in UB rather than reading any index tensor
- keep data layout contiguous in segment-major order

Logical shape:

```text
valuesPing[seg][elem]
```

### Local Index Initialization

`InitLocalIndices` should generate:

```text
idxPing[seg][j] = j
```

for:

- `seg in [0, validSegs)`
- `j in [0, N)`

This is internal segment-local index only.

### Key Transform Phase

`TransformKeys` converts each value into radix-sortable key representation.

Rules:

- unsigned integer -> direct cast to key type
- signed integer -> sign-bit adjusted form
- float types -> current radix twiddle rule
- descending -> reverse sortable key space during transform

This function must be kept semantically aligned with current radix sort behavior.

### One Radix Pass

Each pass consists of:

1. clear bucket state
2. build histogram for all active segments
3. convert histogram to exclusive prefix offsets in place
4. stable scatter to pong buffers
5. swap ping and pong pointers

### Histogram Phase Details

Pseudo-logic:

```cpp
for seg in [0, validSegs):
    clear bucketState[seg][:]

for seg in [0, validSegs):
    for j in [0, N):
        digit = ExtractDigit(keysPing[seg][j], passId)
        bucketState[seg][digit] += 1
```

Optimization opportunities later:

- vectorized bucket accumulation for small `N`
- register buffering for several elements before UB update

The first version should keep this step simple and correct.

### Prefix Phase Details

For each segment independently, convert histogram to exclusive offsets:

```cpp
for seg in [0, validSegs):
    running = 0
    for bucket in [0, bucketNum):
        count = bucketState[seg][bucket]
        bucketState[seg][bucket] = running
        running += count
```

After this phase, `bucketState` becomes the write cursor base for scatter.

### Stable Scatter Phase Details

Pseudo-logic:

```cpp
for seg in [0, validSegs):
    for j in [0, N):
        digit = ExtractDigit(keysPing[seg][j], passId)
        pos = bucketState[seg][digit]
        bucketState[seg][digit] += 1

        keysPong[seg][pos] = keysPing[seg][j]
        valuesPong[seg][pos] = valuesPing[seg][j]
        idxPong[seg][pos] = idxPing[seg][j]
```

Because iteration is in original element order, the pass is stable.

### Ping-Pong Swap

After each pass:

```cpp
swap(keysPing, keysPong)
swap(valuesPing, valuesPong)
swap(idxPing, idxPong)
```

No data copy should be done here. Only references or logical roles should change.

### Store Phase

After the last pass:

- write sorted values back to output tensor
- convert internal local index to output index dtype during writeback

Pseudo-logic:

```cpp
for seg in [0, validSegs):
    for j in [0, N):
        outValues[globalSeg(seg)][j] = valuesPing[seg][j]
        outIndices[globalSeg(seg)][j] = static_cast<OUT_IDX_T>(idxPing[seg][j])
```

### Recommended First-Version Kernel Simplifications

To reduce complexity in the first patch, the kernel should initially avoid:

- separate 4-bit and 8-bit radix variants
- shared helper extraction across all current radix code paths
- advanced vectorized histogram accumulation
- specialized short-`N` micro-optimizations
- extra workspace use beyond UB-local state

The first version should optimize for:

- correctness
- clean core-local batching model
- predictable UB layout
- straightforward debugging

### Suggested Debugging Sequence

Recommended bring-up order:

1. implement one batch load/store with no sorting
2. implement local index initialization
3. implement key transform and verify raw keys
4. implement one radix pass only and verify partial reordering
5. implement full pass loop for one dtype
6. compare against existing sort for small random inputs
7. extend to descending
8. extend to additional dtypes

### Minimal Kernel Pseudocode

```cpp
template <typename T, typename KT, typename OUT_IDX_T, bool IsDescend>
__aicore__ inline void SortRadixSmallAxisBatched<T, KT, OUT_IDX_T, IsDescend>::Process() {
    uint32_t batchNum = tilingData_->keyParams1;
    uint32_t passCount = tilingData_->keyParams3;
    uint32_t S = tilingData_->keyParams0;

    for (uint32_t batchId = GetBlockIdx(); batchId < batchNum; batchId += GetBlockNum()) {
        uint32_t validSegs = ComputeValidSegs(batchId, S, tilingData_->unsortedDimNum);

        LoadBatch(batchId, validSegs);
        InitLocalIndices(validSegs);
        TransformKeys(validSegs);

        for (uint32_t passId = 0; passId < passCount; ++passId) {
            ClearBucketState(validSegs);
            BuildSegmentedHistogram(passId, validSegs);
            BuildSegmentedPrefix(validSegs);
            StableSegmentedScatter(passId, validSegs);
            SwapPingPong();
        }

        StoreBatch(batchId, validSegs);
    }
}
```

This should be used as a structural guide, not copied literally.

## Incremental Implementation Plan

### Phase 1: Minimal Viable Version

Goal:

- build a correct kernel for a narrow but representative subset

Suggested scope:

- `N <= 16`
- signed and unsigned integer types
- output index `int32`
- 8-bit radix passes
- no inter-core synchronization
- no `AscendC::Sort`

Required pieces:

- batch loading
- local index init
- key transform
- segmented histogram
- segmented prefix
- stable segmented scatter
- writeback

### Phase 2: Extend Dtypes

Add support for:

- floating-point types such as `fp16`, `bf16`, and `fp32`
- `bool`
- output `int64`

Key work items:

- unify key transform logic
- verify floating-point ordering semantics
- verify stable behavior for equal values

### Phase 3: Improve Tiling

Refine:

- `S` calculation
- `blockDim` calculation
- dtype-sensitive UB estimation
- threshold selection for entering this path

### Phase 4: Performance Tuning

Study:

- `N = 2, 4, 8, 16`
- common dtypes versus 64-bit dtypes
- 8-bit radix versus 4-bit radix
- histogram and prefix storage compression opportunities

## Validation Plan

Validation should include:

- correctness against existing sort results
- stable ordering for equal values
- ascending and descending modes
- small-axis sweep over `N = 2, 4, 8, 16`
- different `B` scales: small, medium, large
- integer signed/unsigned coverage in Phase 1
- floating-point corner cases: `NaN`, `+0`, `-0`, `inf`, `-inf` after floating-point support is reintroduced
- all supported dtypes after Phase 2

## Main Risks

- inconsistency with existing radix key semantics
- overestimating `S`, causing poor core utilization when `B` is moderate
- underestimating `S`, causing poor amortization and weak speedup
- UB pressure for 64-bit dtypes
- 8-bit radix bucket state consuming too much UB
- incorrect handling of descending ordering if implemented outside key transform

## Recommended First Milestone

The first milestone should be intentionally small:

- small-axis path enabled only for `N <= 16`
- signed and unsigned integer types
- `int32` output index
- one stable ascending radix pipeline with descending handled by key transform
- no inter-core synchronization
- no `AscendC::Sort`

If this first version is correct and shows clear gains over the current row-by-row path, then the design is validated and can be extended safely.

## Summary

Small-axis batched segmented radix is a dedicated optimization path for cases where sort-axis length is small and row-by-row sorting suffers from excessive fixed overhead. The key design choices are:

- batch many complete segments per core
- keep each segment core-local and independent
- use stable radix passes only
- avoid inter-core synchronization
- avoid `AscendC::Sort` as the main primitive
- choose batch size `S` using both UB and parallelism constraints

This provides a practical path to improve small-axis sort performance while keeping the implementation incremental and controllable.
