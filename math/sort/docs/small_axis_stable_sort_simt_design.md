# Small-Axis Stable Integer Sort Design

## 1. Background

The current small-axis schedule in `math/sort` uses a batched segmented radix pipeline for `N <= 16`.

That implementation is functionally correct for the current integer scope, but measured performance is still much worse than the original path in the most important small-axis cases, especially for:

- `int64`
- very small sort axis lengths such as `N = 2, 4, 8`
- large batch dimension `B`

The main issue is no longer correctness. The main issue is algorithmic constant cost.

In the current segmented radix implementation:

- each segment contains very few elements
- but every radix pass still pays fixed histogram / prefix / scatter cost
- `int64` with 8-bit radix requires 8 passes
- the implementation is mostly scalar-loop based rather than using a short-sequence compare-exchange structure

For example, when `N = 2`, the kernel is sorting only two values per row, but it still executes the full segmented radix control flow. That is fundamentally mismatched to the problem size.

## 2. Design Goal

This document defines the next small-axis optimization direction.

The goal is to replace segmented radix for the smallest integer cases with a stable short-sequence sorting path that is:

- stable by construction
- simpler to validate than a custom stable sorting network family
- structurally friendlier to later vector or SIMT optimization
- limited in scope so that host integration changes remain small

Current target scope:

- integer input dtypes only
- output index `int32`
- small sort axis `N <= 16`
- last-dimension sort only
- no GM workspace dependence

Floating-point support is intentionally out of scope for this design.

## 3. Why Not Continue Tuning Small-Axis Radix

The current segmented radix path already has:

- host-side batching and schedule selection
- UB budgeting aligned with kernel layout
- correct segment-local semantics
- required intra-core event synchronization

Yet performance is still poor in the key small-axis cases.

This strongly suggests the dominant problem is not:

- UB underutilization
- a missing event optimization
- a small tiling formula mistake

Instead, the dominant problem is that segmented radix still carries too much fixed control overhead for very short rows.

Possible radix follow-up ideas such as:

- switching from 8-bit radix to 4-bit radix
- additional UB tuning
- local vectorization of key transform

may reduce cost, but they do not change the core mismatch between:

- very small `N`
- many radix passes
- histogram / prefix / scatter structure

Therefore the next main direction should be a stable compare-exchange style algorithm, not another round of incremental radix tuning.

## 4. Chosen Direction

Recommended algorithm:

- stable odd-even sort for `N <= 16`

Reason for choosing it as the next implementation candidate:

- stability rule is simple and explicit
- control flow is easy to review and debug
- correctness validation cost is much lower than a new custom stable sorting network family
- compare pairs in each phase are independent, which gives a clean path to later vector / SIMT optimization

This document does not claim odd-even sort is the final globally optimal short-sequence algorithm on all devices.

It is chosen because it offers the best balance of:

- high confidence in correctness
- low implementation risk
- low validation complexity
- credible performance upside over the current segmented radix path

## 5. Stability Guarantee

The sorting path must remain stable.

For ascending order:

```cpp
swap iff left > right
```

For descending order:

```cpp
swap iff left < right
```

Equal values must never be swapped.

This gives stability directly:

- equal elements preserve original relative order
- no tie-break key is required in the first implementation
- index tensor remains the original segment-local position carried through swaps

This stability rule is one of the main reasons to choose odd-even sort as the next candidate.

## 6. Algorithm Overview

For one segment of length `N`, odd-even sort performs repeated local compare-exchange phases.

For one round:

1. odd phase compares pairs `(1,2), (3,4), ...`
2. even phase compares pairs `(0,1), (2,3), ...`

Repeating this for `N` rounds yields a correct stable sort.

For batched execution:

- one core still processes multiple segments in one batch
- segments remain independent
- each compare-exchange is segment-local
- there is no histogram, prefix, or segmented scatter state

This preserves the current host batching model while replacing the expensive per-segment radix inner loop.

## 7. Recommended Implementation Scope

Phase-one implementation scope for this design:

- `N <= 16`
- `int16`, `uint16`, `int32`, `uint32`, `int64`, `uint64`
- optionally `int8`, `uint8` if code generation remains straightforward
- output index `int32`
- ascending and descending
- stable behavior for duplicate values

The first implementation should not attempt to support:

- floating-point types
- output index `int64`
- mixed algorithm selection inside one kernel
- aggressive element-major relayout

## 8. Integration Strategy

The main goal is to reduce implementation and validation cost.

Therefore the recommended integration strategy is:

- keep the current host schedule branch structure
- keep the current small-axis schedule id `schId = 5`
- keep current batch traversal logic
- keep current `LoadBatch`, `InitIndices`, `StoreBatch` style structure where possible
- replace the segmented radix inner loop with stable odd-even compare-exchange rounds

This means the main structural change is kernel-local, not a full host/kernel redesign.

## 9. Kernel Structure

Recommended kernel shape:

```cpp
template <typename T, typename OUT_IDX_T, bool IsDescend>
class StableSmallAxisSort {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR idx, GM_ADDR workspace,
        const SortRegBaseTilingData *tilingData, TPipe *pipe);
    __aicore__ inline void Process();

private:
    __aicore__ inline uint32_t ComputeValidSegs(uint32_t batchId) const;
    __aicore__ inline void LoadBatch(int64_t segStart, uint32_t validSegs);
    __aicore__ inline void InitIndices(uint32_t validSegs);
    __aicore__ inline void OddEvenPass(uint32_t validSegs, uint32_t startOffset);
    __aicore__ inline void StoreBatch(int64_t segStart, uint32_t validSegs);
};
```

Recommended process skeleton:

```cpp
for (uint32_t batchId = blockIdx; batchId < batchNum; batchId += blockDim) {
    uint32_t validSegs = ComputeValidSegs(batchId);
    if (validSegs == 0) {
        continue;
    }

    int64_t segStart = static_cast<int64_t>(batchId) * segmentsPerBatch;
    LoadBatch(segStart, validSegs);
    InitIndices(validSegs);

    for (uint32_t round = 0; round < segmentLen; ++round) {
        OddEvenPass(validSegs, 1);
        OddEvenPass(validSegs, 0);
    }

    StoreBatch(segStart, validSegs);
}
```

## 10. Data Layout

For the first implementation, keep the existing segment-major layout model.

Recommended first-version UB layout:

```text
values[seg][elem]
indices[seg][elem]
```

Possible implementation choices:

- in-place compare-exchange on one value buffer and one local-index buffer
- plus a dedicated output-index scratch buffer during writeback
- or ping-pong buffers if that reduces implementation complexity

Recommended first choice:

- prefer in-place compare-exchange for `values` and local `indices`
- keep a dedicated `idxOut` scratch buffer for the phase-one writeback path

Reasons:

- UB footprint is much smaller than segmented radix
- no bucket state is needed
- no key buffer is needed for integer compare-based ordering
- no per-pass scatter destination management is needed
- dedicated writeback scratch keeps the first implementation simple and avoids premature aliasing tricks

Element-major relayout may help later vectorization, but it should not be part of the first implementation unless profiling shows it is necessary.

## 11. Vector and SIMT Strategy

Vector and SIMT optimization are important, but they are a follow-up stage, not the first proof step.

Recommended staged strategy:

### Stage A: Baseline stable odd-even kernel

- keep segment-major layout
- implement compare-exchange with straightforward UB access
- validate correctness and stability
- measure whether the algorithm direction is already better than current small-axis radix

### Stage B: Vectorized compare-exchange

- batch multiple compare pairs in the same phase
- use vector-friendly load / compare / select / swap patterns where practical
- reduce scalar loop overhead in `OddEvenPass`

### Stage C: SIMT-assisted execution

- map independent compare pairs or groups of segments onto SIMT-friendly work partitions
- consider register-friendly holding for short sequences
- only introduce more aggressive relayout after baseline profiling proves it is worthwhile

The key rule is:

- do not mix algorithm replacement and aggressive layout redesign in the first patch

## 12. UB Model

Compared with segmented radix, the UB model is much simpler.

A first-order estimate per segment for the current phase-one implementation is:

```text
bytesPerSeg = alignRow(N, valueBytes)
            + alignRow(N, localIndexBytes)
            + alignRow(N, outputIndexBytes)
```

Where:

- `localIndexBytes = sizeof(uint16_t)`
- `outputIndexBytes = sizeof(int32_t)` for the current supported output type

This matches the current implementation shape:

- in-place compare-exchange on `values`
- in-place compare-exchange on local `uint16` indices
- dedicated `idxOut` scratch only for final output conversion

If an implementation keeps ping-pong buffers for simplicity, then:

```text
bytesPerSeg = 2 * alignRow(N, valueBytes) + 2 * alignRow(N, localIndexBytes)
```

Where:

- `valueBytes` is the input dtype width
- `localIndexBytes` is the internal index width

This is significantly smaller than the current segmented radix model because it removes:

- key buffers
- bucket state
- prefix state reuse requirements

It does still include a dedicated `idxOut` conversion scratch for the phase-one stable odd-even writeback path.

This lower UB footprint should allow either:

- larger batch size `S`, or
- the same `S` with a much simpler kernel inner loop

## 13. Host Tiling Impact

Host-side impact should be intentionally limited.

Recommended approach:

- keep `schId = 5` as the small-axis branch for now
- keep existing `N <= 16` threshold as the starting point
- keep current batch computation structure initially
- update UB estimation after the kernel buffer layout is finalized

If later profiling shows that odd-even sort is only better for a subset such as `N <= 8`, then host threshold tuning can be added afterward.

That threshold decision should be performance-driven, not guessed in advance.

## 14. Validation Plan

Validation must cover both correctness and stability.

### Functional Validation

- `N = 2, 4, 8, 16`
- ascending and descending
- `int16`, `int32`, `int64`
- representative unsigned integer coverage

### Stability Validation

- all values equal
- repeated-value patterns such as `[5, 1, 5, 1, ...]`
- rows with clustered duplicates
- verify output indices preserve original order among equal values

### Performance Validation

- compare against current small-axis radix path
- compare against original repository path
- cover batch scales such as small, medium, and large `B`
- focus especially on `int64` with `N = 2, 4, 8, 16`

## 15. Risks

- odd-even may still be suboptimal for `N = 16` on some devices
- vector or SIMT gains may require some layout refinement
- careless compare-exchange implementation can accidentally break stability
- in-place swap implementation must keep value and index movement perfectly aligned

## 16. Fallback and Future Work

If odd-even proves clearly beneficial, it becomes the new baseline small-axis integer kernel.

If it improves `N = 2, 4, 8` but not `N = 16`, then later options include:

- shrinking the host threshold
- using odd-even only for the smallest `N`
- evaluating specialized stable compare-exchange networks as a later optimization stage

The important point is that odd-even is intended as the lowest-risk high-potential replacement candidate, not necessarily the final end state.

## 17. Summary

The current small-axis segmented radix prototype is functionally usable but algorithmically too heavy for very short integer rows.

The recommended next step is:

- replace the radix inner loop with stable odd-even sort
- keep host integration changes small
- validate correctness and stability first
- then introduce vector and SIMT optimizations in controlled stages

This gives the best balance between:

- strong chance of meaningful performance improvement
- stable sorting guarantee
- manageable implementation scope
- manageable validation cost
