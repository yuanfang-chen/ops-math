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

Current implementation status:

- the stable odd-even path is already integrated into the small-axis schedule branch
- `int64 + int32 index` single-template compilation succeeds
- measured results show strong gains for `N = 2, 4, 8`
- measured results show current kernel implementation is still not competitive for `N = 16`

Therefore the next priority is not to change the algorithm again, but to optimize the stable odd-even kernel implementation so that the profitable range can extend to larger small-axis cases, especially `N = 16`.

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

That algorithm decision is now considered settled for the current stage. The next work item is kernel optimization.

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

Measured results already support this decision for `N = 2, 4, 8`. The remaining question is how to optimize the implementation so that `N = 16` also becomes profitable.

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

## 11. Kernel Optimization Strategy

The baseline stable odd-even kernel is already enough to validate the algorithm direction.

The next stage is implementation optimization, with one specific performance target:

- keep the strong gains for `N = 2, 4, 8`
- improve the current `N = 16` behavior until it is at least competitive with the original path

### 11.1 Current Performance Reading

Observed benchmark behavior indicates:

- `N = 2` is strongly profitable
- `N = 4` is strongly profitable
- `N = 8` is generally profitable
- `N = 16` is the main weak point in the current implementation

This means the core algorithm is acceptable, but the current kernel realization still has too much scalar overhead for the larger end of the small-axis range.

### 11.2 Optimization Priority

The main optimization target is `OddEvenPass`.

Current bottleneck characteristics:

- nested scalar loops over segment and pair index
- repeated address calculation for each compare-exchange pair
- scalar value swap plus scalar index swap for every local exchange
- repeated round overhead becomes much more visible for `N = 16`

Therefore optimization should focus first on reducing the cost of one odd-even phase rather than redesigning host tiling or changing algorithm family again.

### 11.3 Recommended Staged Strategy

#### Stage A: Execution-order optimization inside current layout

- keep the current segment-major UB layout
- keep the current stable odd-even algorithm
- reorganize `OddEvenPass` to process one pair position across many segments instead of finishing one segment at a time where practical
- reduce scalar loop and address-generation overhead

This stage is intended to be low risk and compatible with current validation.

Recommended implementation detail for Stage A:

- change the current loop organization from `for seg -> for pair` toward `for pair -> for seg`
- keep the same compare-exchange rule and output semantics
- use pointer increment by row stride where practical to reduce repeated offset computation

This does not require changing the UB layout itself. It only changes how the current layout is traversed.

#### Stage A.1: Why stride copy is not suitable for LoadBatch/StoreBatch

Stride copy via `DataCopyExtParams.{srcStride, dstStride}` was considered but rejected for the current segment-major layout.

Reason:

- `dstStride` unit is 32 bytes for GM→UB copy
- `srcStride` unit is 32 bytes for UB→GM copy
- `segmentLen` is at most 12, and `valueRowElems_` is aligned to `blockUbSize_`
- `(valueRowElems_ - segmentLen_) * sizeof(T) / 32` is not guaranteed to be an integer for all dtype

Example for `int64` with `segmentLen = 12`:

- `sizeof(int64) = 8`
- `valueRowElems_` is aligned, but `(valueRowElems_ - 12) * 8 / 32` may not be integer

Therefore the current per-segment loop is the correct approach. Each segment's GM and UB addresses are properly aligned individually.

#### Stage B: Partial unrolling and short-`N` specialization

- add more static structure for `N = 2, 4, 8, 16`
- reduce branch and loop overhead in round traversal
- especially optimize the `N = 16` path where current performance is weakest

This does not require changing the sorting rule or stability rule.

This stage has now been deprioritized.

Updated conclusion:

- do not continue expanding `segmentLen == 16` specialization
- keep only one general odd-even implementation for the current small-axis kernel
- if future work continues, prefer changing work-unit shape or host coverage rather than adding more `N = 16`-specific structure
- host routing should be batch-aware and machine-aware instead of using one hard-coded axis threshold for all dtypes

Reason:

- measured data shows profitability depends on both dtype and effective batch parallelism
- repeated attempts to improve `N = 16` in-place did not justify the added code complexity
- more `N = 16` specialization is not aligned with the current maintenance and design goal
- the observed practical boundary differs between:
  - `int64 / uint64`
  - `int32 / uint32`
  - `int16 / uint16`
  - `int8 / uint8`
- large-batch results also show that the profitable axis range can expand when core coverage is high enough

Current routing principle:

- keep kernel implementation general
- let host routing decide whether the stable small-axis path is worth using
- make that decision with machine-aware signals that are already available in tiling:
  - `maxCoreNum`
  - `ubSize`
  - estimated `batchSize`
  - estimated `batchNum`
  - resulting `blockDim`

This means the host should distinguish at least two notions:

- conservative practical boundary for ordinary batch sizes
- expanded boundary when batching is large enough to cover the machine well

#### Stage C: Vector-friendly compare-exchange

- batch compare-exchange work for multiple segments on the same pair position
- use vector-friendly load / compare / select / swap patterns where practical
- keep value and index movement tightly coupled

This stage should improve the throughput of one odd-even phase without changing visible semantics.

Recommended implementation direction for Stage C:

- keep compare-exchange as the semantic unit
- batch multiple segments on the same pair position in one inner block
- avoid decoupling value movement from index movement
- introduce helper functions so that scalar and future vector forms share the same stability rule

#### Stage C.1 Current status of `Reg` exploration

`Reg`-based compare-select has already been explored once for the small-axis odd-even path.

There have now been two materially different `Reg` exploration attempts for the `int64` path:

- an earlier direct main-path replacement attempt that was incorrect and much slower
- a later structured verification attempt that fixed the obvious semantic wiring issues but exposed a compiler/backend limitation for `int64`

What was tried:

- keep the current segment-major layout
- gather one pair position across multiple segments into temporary contiguous scratch
- use `Reg::Compare<int64_t, CMPMODE::GT/LT>` on values
- reuse the same predicate for both:
  - value `Reg::Select(...)`
  - local-index `Reg::Select(...)`
- scatter the updated values and indices back to the original layout

Observed result from the first direct main-path prototype:

- compilation succeeded
- runtime correctness was not preserved
- performance became much worse, with measured latency increasing by about one order of magnitude

Observed result from the later structured verification attempt:

- the frontend/type-check path was fixed so the code compiled through semantic analysis
- the helper `RegLanesPerT<T>()` had to be removed/inlined because a plain host function cannot be called from `__aicore__` code
- direct `uint16 -> int64` and `int64 -> uint16` casts in the scratch-index widen/narrow path had to be rewritten through `uint32` to avoid unsupported small-to-wide legalization patterns
- after those fixes, `Sort_int64_int32` still failed in bisheng backend code generation with:

```text
fatal error: error in backend: Do not know how to split the result of this operator!
```

- the failure happened during AIV kernel compilation, before runtime validation
- a scalar-only version of the same batched helper compiled successfully for `Sort_int64_int32`, which isolates the failure to the `Reg` `int64` vector path rather than to the gather/scatter structure itself

Current conclusion:

- a direct `scalar gather -> Reg compare/select -> scalar scatter` replacement is not acceptable as a main-path optimization
- the earlier runtime-failing prototype was consistent with either:
  - predicate-to-index application mismatch, or
  - excessive gather/scatter overhead overwhelming any vector compare benefit
- the later structured attempt shows an additional, stronger blocker for `int64`:
  - current bisheng backend code generation does not reliably lower the required `Reg` `B64` compare/select path for this kernel shape

Therefore, `Reg` work should continue only in controlled verification form first, not as a direct performance patch.

#### Stage C.2 Why the first `Reg` prototype failed to qualify

The main-path prototype was useful because it reduced uncertainty about API availability, but it did not satisfy the two required conditions for adoption:

- exact semantic equivalence to the scalar stable compare-exchange
- clear performance benefit for the target `int64, N = 16` cases

The likely problem areas are now more focused:

- the current value path uses `int64` compare with B64 register traits
- the index path uses `uint16` local indices
- compilation success does not prove that the predicate consumes lanes identically between these two paths
- even if the predicate is correct, the current layout forces scalar gather and scalar scatter around the `Reg` core

This means the next verification step must answer a narrower question first:

- does the `Reg` compare-select block produce exactly the same pairwise value/index result as the scalar reference for the same inputs

Only after that is proven should performance work resume.

For `int64`, there is now a stricter prerequisite before returning to performance work:

- the compiler/backend must first be shown able to compile the chosen `Reg` `B64` compare/select sequence in this kernel context

#### Stage C.3 Recommended verification method before any new `Reg` patch

Do not reattach `Reg` compare-exchange directly to the formal sorting path yet.

Instead, use a side-by-side verifier inside the kernel source that keeps the formal path unchanged.

Recommended verifier shape:

- keep `CompareExchangePairAcrossSegs(...)` on the scalar reference path
- add a debug-only helper such as:

```cpp
VerifyRegCompareExchangePair(validSegs, pairOffset)
```

- the helper should:
  - sample a small number of segment lanes for one pair position
  - run a `Reg` compare-select sequence on scratch data only
  - independently compute the scalar reference result on the same sampled lanes
  - compare the two results lane by lane
  - report mismatch without changing the formal sort output

The purpose of this helper is diagnostic isolation:

- if mismatch exists, the problem is in the `Reg` local semantics, not in the global odd-even schedule
- if no mismatch exists, then the remaining problem is dominated by layout and data movement cost
- if compilation still fails before runtime, then the blocking issue is compiler/backend support rather than local compare-exchange semantics

#### Stage C.4 Current verifier status

A compile-time side-by-side verifier / prototype path was added and exercised in the kernel source for the current stage.

Current properties of the verifier:

- it lives in `math/sort/op_kernel/arch35/sort_radix_small_axis_batched.h`
- it does not replace the formal scalar compare-exchange path
- it verifies only the local pairwise `Reg` semantics against scalar reference logic
- during the latest attempt, the structured batched helper was compiled directly against the trimmed `Sort_int64_int32` binary config rather than only through an unreachable anchor
- the formal runtime path was restored after the backend failure was confirmed

This is intentional. At the current stage, the priority is to keep the production path correct while making `Reg` verification easy to revisit later without leaving experimental code on the hot path.

#### Stage C.5 Confirmed compiler findings from the latest `int64` attempt

The latest `Sort_int64_int32`-only compilation attempt established the following concrete facts:

- `Reg` API headers for arch35 do contain `int64` / `B64` implementations for:
  - `Reg::Compare<T, CMPMODE::GT/LT>`
  - `Reg::Select<T>`
  - `Reg::LoadAlign<T>`
  - `Reg::StoreAlign<T>`
  - `Reg::CreateMask<T>()`
- one 256-bit register holds 4 lanes of `int64`
- local sort indices still use `uint16`, so any shared swap mask requires lane-compatible widening before reuse on the index path
- that semantic issue can be addressed by widening indices before select and narrowing after select
- however, semantic cleanup is not sufficient: the `Reg` `int64` path still fails in backend lowering for this kernel

Operationally, this means:

- `int64` `Reg` support in headers is not enough to treat the path as production-viable
- for the current toolchain, Stage C should treat `int64` `Reg` work as compiler-blocked unless a smaller reproducer or alternate intrinsic form proves otherwise

#### Stage C.6 What the verifier must prove

Before any future `Reg` compare-exchange patch is allowed back into the main path, the verifier should demonstrate all of the following on the exact same sampled lanes:

- value-left equals scalar reference value-left
- value-right equals scalar reference value-right
- index-left equals scalar reference index-left
- index-right equals scalar reference index-right
- equal values still do not swap

This must hold for:

- ascending and descending
- duplicate-heavy inputs
- `int64` as the first focus dtype
- `segmentLen = 16` as the first focus shape

The key review rule remains unchanged:

- values and indices are only considered correct if they are both driven by one semantically identical swap decision

#### Stage C.7 Immediate implication for optimization strategy

Because the first `Reg` prototype was both incorrect and slower, and the later `int64` `Reg` attempt is compiler-blocked, the near-term optimization strategy should remain conservative:

- keep the scalar small-axis kernel as the formal path
- treat `Reg` as a semantics-verification topic first
- treat `int64` `Reg` vectorization specifically as toolchain-blocked for now
- do not claim vectorization progress until side-by-side equivalence is proven
- only revisit performance measurement after the local `Reg` block is shown to be bit-for-bit behaviorally aligned with scalar reference behavior and to compile reliably on the target toolchain

#### Stage D: SIMT-assisted execution

- map independent compare pairs or segment groups to SIMT-friendly work partitions
- evaluate register-friendly holding for short fixed rows
- introduce more aggressive relayout only if profiling shows the current segment-major layout blocks further gains

#### Stage D.1 Direct-SIMT compare-exchange result

A direct SIMT version of `CompareExchangePairAcrossSegs(...)` has already been tried once and should currently be treated as a failed path.

What was tried:

- keep the current segment-major layout
- keep the existing stable odd-even algorithm unchanged
- SIMT-launch one helper for a fixed pair position
- let each thread handle one or more segments:
  - load `(left, right)` for its segment
  - perform strict stable compare-exchange
  - update local indices in place

What happened:

- the small-axis stable batched branch was confirmed to be selected
- after enabling the direct SIMT helper, runtime failed with `ACL_ERROR_RT_PARAM_INVALID`
- changing only the launch thread count did not solve the problem

Current conclusion:

- direct SIMT replacement of `CompareExchangePairAcrossSegs(...)` is not a good fit for the current implementation shape
- this path should be reverted rather than tuned further in place

#### Stage D.2 Why this direct-SIMT path is a poor fit

The failure is not just a thread-count issue. The more important mismatch is structural.

Reference SIMT patterns in the existing sort/rand kernels are typically:

- linear-index traversal
- one thread handles one or more logically contiguous items
- the helper operates on large linear regions or scatter targets
- the launch unit is a mature data-parallel kernel, not a tiny in-place sorting primitive

The attempted small-axis SIMT helper differed in several important ways:

- it operated on a strided segment-major layout
- it performed in-place pairwise swaps rather than simple linear writes
- it used SIMT for a very small compare-exchange primitive instead of a larger linear work unit
- it passed a pair-offset view into UB rather than a naturally linear buffer base

This is close enough to compile, but not close enough to assume runtime legality or performance viability.

#### Stage D.3 Immediate strategy update after the direct-SIMT failure

Do not continue polishing the current direct-SIMT `CompareExchangePairAcrossSegs(...)` experiment.

Recommended action:

- revert the direct-SIMT helper and return to the last stable scalar implementation
- treat the result as evidence about implementation shape, not as proof that SIMT is useless overall

The proper takeaway is:

- SIMT may still be useful
- but not when attached directly to the current strided in-place pair-swap primitive

If SIMT is revisited later, the next candidate should look more like the repository’s mature SIMT patterns:

- a more linear work unit
- a more explicit packed/relayout stage before the SIMT phase
- or a later-stage scatter/writeback style operation rather than direct in-place compare-exchange on the current layout

### 11.4 What Not To Change First

At this stage, avoid doing all of the following at once:

- changing the host entry predicate aggressively
- replacing odd-even with a new algorithm family
- introducing a new global layout model
- mixing algorithm redesign and micro-optimization in one patch

The implementation problem is now concentrated enough that kernel optimization should be isolated and measured first.

### 11.5 Suggested Kernel Refactor Plan

To make Stage A through Stage C practical, the kernel should be refactored into smaller helpers.

Recommended helper split:

- `CompareExchangePair(...)`
- `OddEvenPassByPair(...)`
- `ProcessGeneralOddEven(validSegs)`
- `ProcessLen16(validSegs)`

Suggested intent of each helper:

- `CompareExchangePair(...)`
  - owns the strict stable swap rule
  - updates both value and index together
- `OddEvenPassByPair(...)`
  - traverses one phase in pair-major order
  - becomes the main target for address and execution-order optimization
- `ProcessGeneralOddEven(validSegs)`
  - keeps the generic path for arbitrary `N <= 16`
This helper split remains useful, but the dedicated `ProcessLen16(validSegs)` style specialization should now be removed rather than expanded.

### 11.6 Stability Preservation During Optimization

Kernel optimization must not weaken the stability contract.

Required invariant during all later optimizations:

- value movement and index movement must always stay paired
- equal values must still never be swapped
- helper refactors must not convert the stable strict comparison into a non-strict compare-select rule

Recommended review focus for every optimization patch:

- is the compare condition still strict
- are value and index updated in the same branch
- is there any fast path that can reorder equal values accidentally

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

If later profiling still shows that odd-even sort is only better for a subset such as `N <= 8`, then host threshold tuning can be added afterward.

That threshold decision should be performance-driven, not guessed in advance.

At the current stage, host threshold narrowing is treated as a fallback, not the first choice. The preferred path is to optimize the kernel first and re-evaluate the profitable `N` range afterward.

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
- treat `N = 16` as the primary optimization target in the next tuning round

## 15. Risks

- odd-even may still be suboptimal for `N = 16` on some devices
- vector or SIMT gains may require some layout refinement
- careless compare-exchange implementation can accidentally break stability
- in-place swap implementation must keep value and index movement perfectly aligned
- over-optimizing `OddEvenPass` can accidentally decouple value and index movement or introduce hidden ordering bugs

## 16. Fallback and Future Work

If odd-even proves clearly beneficial, it becomes the new baseline small-axis integer kernel.

If kernel optimization still leaves `N = 16` unprofitable, then later options include:

- shrinking the host threshold
- using odd-even only for the smallest `N`
- evaluating specialized stable compare-exchange networks as a later optimization stage

The important point is that odd-even remains the current mainline algorithm choice. Host threshold shrink or specialized network introduction should be considered only after the current kernel optimization path has been explored.

## 17. Summary

The current small-axis segmented radix prototype is functionally usable but algorithmically too heavy for very short integer rows.

The recommended next step is:

- keep the stable odd-even algorithm choice
- optimize the kernel implementation, especially `OddEvenPass`
- target `N = 16` as the next main performance milestone
- preserve correctness and stability while introducing vector and SIMT optimizations in controlled stages

This gives the best balance between:

- strong chance of meaningful performance improvement
- stable sorting guarantee
- manageable implementation scope
- manageable validation cost
