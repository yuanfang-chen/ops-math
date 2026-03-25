# AscendC Kernel and Tiling Checklist

## Purpose

This checklist is extracted from issues exposed during the first implementation of the small-axis batched radix path and the follow-up fix.

Use it before submitting any new Sort schedule, Tiling change, or AscendC kernel path.

The goal is simple:

- keep host tiling and kernel resource usage consistent
- catch synchronization bugs before bring-up failures
- avoid high-blast-radius config changes for phase-one implementations
- keep prototype debug code out of final submissions

## 1. Host Tiling and Kernel Resource Model Must Match

### 1.1 UB budget is based on real kernel buffers

- Confirm `bytesPerSeg`, `tmpUbSize`, and any reserve formula are derived from the buffers the kernel actually allocates.
- Count ping and pong buffers explicitly; do not rely on an abstract design formula if the kernel layout differs.
- Include row alignment to `blockUbSize` when buffer rows are aligned in the kernel.
- If a buffer is reused after sorting or after a phase barrier, document that reuse and remove the extra allocation from the model.

### 1.2 Host estimator and kernel layout share the same assumptions

- The host-side estimator must use the same row stride, alignment rule, bucket layout, and index width as the kernel.
- Do not let the design doc, host estimation code, and kernel implementation drift into three different models.
- If the schedule is phase-one only, encode that limitation directly in the predicate instead of assuming later code will protect it.

### 1.3 Scope restrictions are enforced, not implied

- If the kernel only supports `fp32 + int32`, the schedule predicate must reject all other combinations.
- If the kernel depends on `sizeof(T) == sizeof(OUT_IDX_T)` for scratch reuse, guard it explicitly.
- If the path only supports `N <= threshold`, keep the threshold in one place and use it consistently.

## 2. Synchronization Must Be Proven, Not Assumed

### 2.1 GM to UB and UB to GM paths have matching events

- After `DataCopy` or `DataCopyPad` from GM to UB, ensure the required `MTE2` to scalar/vector wait is present before data is consumed.
- Before writing UB results back to GM, ensure prior scalar/vector writes are visible to `MTE3`.
- After GM writeback, ensure completion is visible before the buffer is reused or the function exits if required by the pipeline.

### 2.2 Vector initialization and scalar loops are ordered correctly

- If `Duplicate` or other vector ops initialize buffers later read by scalar code, add the required vector-to-scalar wait.
- If scalar code writes a scratch buffer later consumed by `MTE3`, add the required scalar-to-MTE3 wait.
- Do not rely on empirical success from short tests; event ordering must be explicit.

### 2.3 Every phase boundary is reviewed

- Load phase
- Buffer clear/init phase
- Histogram/prefix/scatter phase transitions
- Output conversion phase
- Final store phase

For each boundary, answer: who produced the data, who consumes it next, and what event guarantees visibility?

## 3. Scratch Reuse Must Be Intentional and Guarded

### 3.1 Reuse idle buffers before adding new ones

- Before introducing a new UB scratch buffer, check whether an existing ping or pong buffer is idle in that phase.
- Prefer reuse if it reduces UB pressure without creating aliasing ambiguity.
- If reuse depends on dtype size equivalence or row-stride equivalence, state that in code comments near the reinterpret or cast site.

### 3.2 Reinterpret casts need invariants

- When reusing a value buffer as index scratch, verify size and stride compatibility.
- Keep the invariant narrow and explicit; do not silently assume future dtype extension will remain valid.
- If later dtype support breaks the invariant, either split the path or change the resource model first.

## 4. Config and Registration Changes Must Match Real Support

### 4.1 Do not widen registration before kernel support exists

- `sort_binary.json`, kernel dispatch, and host schedule predicates must describe the same support matrix.
- A phase-one implementation should register only the combinations that are actually validated.
- Temporary config narrowing for debug is acceptable during bring-up, but it must not be mistaken for the intended final support surface.
- Before submission, restore or explicitly justify any temporary registration shrink and verify the blast radius.

### 4.2 High-blast-radius config edits need extra review

- Large generated-json diffs are easy to get wrong and hard to review.
- Recheck whether the edit accidentally drops existing dtype combinations or binaries.
- Prefer the smallest possible config delta that exposes the new path.
- If a large config reduction is used only to simplify debugging, keep that state temporary and do a final pre-submit pass against the intended registration set.

## 5. Debug Bring-up Code Must Not Leak into Final Submission

### 5.1 Remove temporary diagnostics

- `printf`, temporary tracing, one-off counters, and local bring-up probes are fine during debugging.
- Delete or gate temporary diagnostics before submission.
- If a debug aid is still needed, wrap it behind an existing debug macro or a well-scoped temporary flag.

### 5.2 Keep comments at invariant level

- Comments should explain resource reuse, synchronization assumptions, or non-obvious invariants.
- Comments should not narrate obvious code flow.

## 6. Design Doc, Code, and Fixes Must Stay Aligned

### 6.1 Update the design doc when implementation reality changes

- If kernel implementation introduces aligned row strides, update the UB formula in the design doc.
- If output conversion reuses an idle buffer, update the layout section and remove stale buffer descriptions.
- If phase-one scope narrows, reflect that in the doc instead of leaving future-looking claims unqualified.

### 6.2 Do not let a fix live only in code

- When a bug fix changes the real invariants, capture it in the nearby design note or checklist.
- The next implementation should inherit the lesson, not rediscover it.

## 7. Pre-Submission Review Questions

Before sending a commit, answer these questions with a concrete yes:

- Does host UB estimation equal kernel real allocation under the same alignment rules?
- Does every producer-consumer boundary have an explicit event or a guaranteed ordered primitive?
- Does the registration/config surface match the actually supported dtype and index combinations?
- Did I reuse scratch safely before adding new UB buffers?
- Did I remove temporary debug output?
- Did I update the design doc when implementation details changed?

If any answer is no, the patch is not ready.

## 8. Recommended Use in Sort Development

Use this checklist for changes under at least these files:

- `math/sort/op_host/arch35/sort_tiling_arch35.cpp`
- `math/sort/op_kernel/arch35/*.h`
- `math/sort/op_kernel/sort_apt.cpp`
- `math/sort/op_host/config/ascend950/sort_binary.json`
- `math/sort/docs/*.md`

Recommended workflow:

1. Draft the design or change scope.
2. Map host estimation fields to kernel buffers one by one.
3. Review every phase boundary for event correctness.
4. Review registration and config blast radius.
5. Remove bring-up code.
6. Update the design doc and this checklist if a new class of bug was found.
