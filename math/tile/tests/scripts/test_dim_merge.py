import numpy as np

def tile_ref(x, multiples):
    """numpy reference tile"""
    return np.tile(x, multiples)

def merge_dims(shape, multiples):
    """
    Merge adjacent dimensions to maximize innerDim.
    Returns (new_shape, new_multiples).
    
    Rules (applied from innermost outward):
      Rule A: mult[d]==1 -> merge dim d into inner (innerDim *= shape[d])
      Rule B: adjacent dims with same mult and both shape>1 -> merge
      Rule C: shape[d]==1 -> squeeze out (pure broadcast, absorbed by outer repeat)
    """
    s = list(shape)
    m = list(multiples)
    
    # Step 1: squeeze shape==1 dims (Rule C)
    ns, nm = [], []
    for i in range(len(s)):
        if s[i] == 1 and m[i] == 1:
            continue  # trivial dim, remove
        ns.append(s[i])
        nm.append(m[i])
    if not ns:
        ns, nm = [1], [1]
    s, m = ns, nm
    
    # Step 2: merge from inner outward where mult[d]==1 (Rule A)
    ns, nm = [s[-1]], [m[-1]]
    for i in range(len(s)-2, -1, -1):
        if nm[0] == 1 and m[i] == 1:
            # both inner group and this dim have mult=1, merge
            ns[0] = s[i] * ns[0]
        elif m[i] == 1 and ns[0] != 0:
            # this dim mult=1, but inner already has mult>1
            # can't merge into inner, keep separate
            ns.insert(0, s[i])
            nm.insert(0, m[i])
        else:
            ns.insert(0, s[i])
            nm.insert(0, m[i])
    s, m = ns, nm
    
    # Step 3: merge adjacent dims with same mult (Rule B)
    ns, nm = [s[-1]], [m[-1]]
    for i in range(len(s)-2, -1, -1):
        if m[i] == nm[0] and s[i] > 1 and ns[0] > 1:
            ns[0] = s[i] * ns[0]
        else:
            ns.insert(0, s[i])
            nm.insert(0, m[i])
    s, m = ns, nm
    
    # Step 4: merge trailing mult==1 dims into inner (Rule A again after Rule B)
    ns, nm = [s[-1]], [m[-1]]
    for i in range(len(s)-2, -1, -1):
        if m[i] == 1 and nm[0] != 1:
            # can merge if this dim is just pass-through
            ns[0] = s[i] * ns[0]
            # mult stays as inner's mult
        elif m[i] == 1 and nm[0] == 1:
            ns[0] = s[i] * ns[0]
        else:
            ns.insert(0, s[i])
            nm.insert(0, m[i])
    s, m = ns, nm
    
    return tuple(s), tuple(m)

# Test cases
cases = [
    # (shape, multiples, description)
    ((256, 256, 4), (2, 2, 2), "large_3D: all mult=2"),
    ((1, 1024), (1024, 1), "large_broadcast: mult=[1024,1]"),
    ((128,), (8192,), "large_1D_repeat: 1D"),
    ((1024, 1024), (2, 2), "large_2D"),
    ((4,), (3,), "1D_basic"),
    ((2, 3), (3, 2), "2D_basic"),
    ((1, 256), (64, 1), "2D_row_broadcast"),
    ((128, 1), (1, 256), "2D_col_broadcast"),
    ((2, 3, 4), (1, 2, 3), "3D_basic"),
    ((1, 1, 1, 8), (2, 3, 4, 1), "4D_broadcast"),
    ((7,), (5,), "1D_nonalign"),
    ((3, 5), (2, 7), "2D_nonalign"),
    ((1, 1, 1), (2, 3, 4), "all_ones_input"),
    ((1,), (1,), "single_elem_noop"),
    ((4, 4, 4, 4), (2, 2, 2, 2), "4D_small_all_same_mult"),
]

print("=" * 80)
print("Dimension Merge Validation")
print("=" * 80)

all_pass = True
for shape, mult, desc in cases:
    ms, mm = merge_dims(shape, mult)
    
    # Verify: tile with original == tile with merged
    np.random.seed(42)
    x = np.random.randn(*shape).astype(np.float32)
    ref = tile_ref(x, mult)
    
    x_merged = x.reshape(ms)
    ref_merged = tile_ref(x_merged, mm)
    
    match = np.array_equal(ref.flatten(), ref_merged.flatten())
    
    inner_orig = shape[-1]
    inner_merged = ms[-1]
    speedup = inner_merged / inner_orig if inner_orig > 0 else 0
    
    status = "PASS" if match else "FAIL"
    if not match:
        all_pass = False
    
    print(f"  [{status}] {desc}")
    print(f"         orig: shape={shape} mult={mult} inner={inner_orig}")
    print(f"       merged: shape={ms} mult={mm} inner={inner_merged} ({speedup:.0f}x)")

print()
print("ALL PASSED" if all_pass else "SOME FAILED")
