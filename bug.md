# Bug 1: GPU page fault in reduce autotuning on HIP (RDNA4, gfx1150)

**Status**: FIXED (commit `8863017`)

## Summary

The plane and cube reduce routines incorrectly choose `BoundChecks::None` for certain
`vector_size` / `line_size_input` / `plane_size` combinations, allowing unchecked vectorized
reads past the end of the input tensor. This causes a GPU page fault and MODE2 GPU reset on
AMD RDNA4 (gfx1150) during reduce autotuning under memory pressure.

## Observed behavior

During F32 argmax on shape `[1, 1, 2048]` (axis=2, contiguous), the autotuner benchmarks 6
strategies. One of the plane or cube strategies triggers:

```
Memory access fault by GPU node-1 on address 0x7f7995200000.
  Reason: Page not present or supervisor privilege.
```

Kernel log:
```
amdgpu: [gfxhub] page fault (src_id:0 ring:24 vmid:8)
  GCVM_L2_PROTECTION_FAULT_STATUS: 0x00801031
  Faulty UTCL2 client ID: TCP (0x8)
  PERMISSION_FAULTS: 0x3
```

This triggers a MODE2 GPU reset. The autotuner recovers and caches a working strategy, so
subsequent runs with a warm cache work fine.

### Autotune key

```
ElemInput: Float(F32), ElemOutput: Int(I32), ElemAcc: Float(F32),
AxisIsContiguous: true, VectorSize: 1024, VectorCount: 1
```

(VectorSize is anchored with `exp(min=16, max=1024, base=4)`, so the actual tensor dimension
of 2048 gets anchored to 1024.)

### Reproducing

The crash occurred consistently during full model inference (Qwen3-TTS code predictor, ~15
argmax calls per frame) but did NOT reproduce in a standalone test binary. It requires GPU
memory pressure to trigger — the out-of-bounds read only faults when adjacent pages are
unmapped.

1. Delete the autotune cache: `rm target/autotune/*/device-0-0-hip/*reduce*.json.log`
2. Run within a workload with significant GPU memory pressure
3. Check `journalctl -b | fgrep 'kernel: amdgpu' | grep fault`

## Root cause

### The BoundChecks decision in `plane.rs` and `cube.rs`

Both routines use the same heuristic to decide whether bounds checking is needed:

```rust
// crates/cubek-reduce/src/routines/plane.rs:103-110
let work_size = match settings.line_mode {
    LineMode::Parallel => problem.vector_size / settings.line_size_input,
    LineMode::Perpendicular => problem.vector_size,
};
let bound_checks = match work_size.is_multiple_of(plane_size as usize) {
    true => BoundChecks::None,
    false => BoundChecks::Mask,
};
```

```rust
// crates/cubek-reduce/src/routines/cube.rs:110-117
let work_size = match settings.line_mode {
    LineMode::Parallel => problem.vector_size / settings.line_size_input,
    LineMode::Perpendicular => problem.vector_size,
};
let bound_checks = match work_size.is_multiple_of(cube_size as usize) {
    true => BoundChecks::None,
    false => BoundChecks::Mask,
};
```

This checks whether the number of line-sized chunks (`work_size`) divides evenly by the
device dimension (`plane_size` or `cube_size`). If so, it assumes no thread will read
out-of-bounds and skips all bounds checking.

### Why this is wrong

For shape `[1, 1, 2048]`, `problem.vector_size = 2048`. With `plane_size = 32` (wave32 on RDNA4):

| `line_size_input` | `work_size = 2048 / line_size` | `work_size % 32` | `BoundChecks` |
|---|---|---|---|
| 1 | 2048 | 0 | **None** |
| 2 | 1024 | 0 | **None** |
| 4 | 512 | 0 | **None** |
| 8 | 256 | 0 | **None** |
| 16 | 128 | 0 | **None** |
| 32 | 64 | 0 | **None** |
| 64 | 32 | 0 | **None** |

All of these pass the divisibility check, so `BoundChecks::None` is chosen.

But the check only validates that the *iteration count* divides evenly — it does NOT validate
that the *total bytes accessed* fit within the allocated buffer. The reader in `parallel.rs`
creates a plain 1D view over the entire input tensor and reads at computed offsets:

```rust
// crates/cubek-reduce/src/components/readers/parallel.rs:58
view: input.view(PlainLayout::new(input.len()))
```

```rust
// parallel.rs:80-85 (read_cube)
let plane_pos = line_index * CUBE_DIM as usize;
let unit_pos = UNIT_POS as usize;
let pos = plane_pos + unit_pos;
let offset = pos + self.batch_offset;
let item = self.bound_checks.read(pos, offset, &self.view);
```

When `BoundChecks::None`, `read()` does an unchecked `view[offset]`, which reads
`line_size_input` elements starting at the offset. If the last thread's read extends past
the tensor boundary, this accesses unmapped memory.

### Why it doesn't always crash

The out-of-bounds read accesses memory *past the end* of the tensor's allocation. Whether
this faults depends on what's mapped at that address:

- If the GPU allocator placed another buffer immediately after: silent corruption (reads
  garbage but doesn't fault)
- If the page is unmapped (common under memory pressure/fragmentation): **page fault**

This explains why the crash only manifests in large workloads with fragmented GPU memory,
not in standalone tests where the allocator has plenty of contiguous space.

## Environment

- GPU: AMD Radeon 8060S (RDNA4, gfx1150, wave32)
- OS: NixOS, kernel 6.19.6
- ROCm: via cubecl-hip (HIP 7.2)

## Suggested fix

The `BoundChecks::None` heuristic must also account for the fact that each thread reads
`line_size_input` elements. A safe check would additionally verify that the total access
(`work_size * line_size_input`) does not exceed `problem.vector_size`, or equivalently
that `problem.vector_size` is an exact multiple of `device_dim * line_size_input`:

```rust
// plane.rs
let bound_checks = match work_size.is_multiple_of(plane_size as usize)
    && problem.vector_size.is_multiple_of(plane_size as usize * settings.line_size_input)
{
    true => BoundChecks::None,
    false => BoundChecks::Mask,
};
```

```rust
// cube.rs
let bound_checks = match work_size.is_multiple_of(cube_size as usize)
    && problem.vector_size.is_multiple_of(cube_size as usize * settings.line_size_input)
{
    true => BoundChecks::None,
    false => BoundChecks::Mask,
};
```

Alternatively, always use `BoundChecks::Mask` for small reduces (`vector_count == 1`) as
a conservative fix, since the masking overhead is negligible relative to kernel launch cost
for these cases.

---

# Bug 2: BF16 ArgMax returns out-of-bounds index on HIP (gfx1150/gfx1151)

**Status**: FIXED (commit `d69b81f`)

## Summary

`Tensor::argmax()` on a BF16 tensor of shape `[1, 1, 2048]` occasionally returns `2048`
(== dimension size) instead of a valid index in `[0, 2047]`. This causes out-of-bounds
embedding table lookups, triggering GPU page faults that crash the entire machine (GPU
reset fails, requires hard reboot).

## Environment

- Hardware: AMD Radeon 8060S (RDNA 3.5, gfx1150/gfx1151)
- Backend: `Rocm<half::bf16>` (HIP 7.2)
- Burn 0.20.1 with local cubecl/cubek
- cubecl includes fix for `__hmax`/`__hmin` → `max_bfloat16`/`min_bfloat16` (commit `48e7df46`)
- cubek includes Bug 1 fix (commit `8863017`)

## Reproduction

In a Qwen3-TTS code predictor, each frame generates 15 acoustic codes via
`logits.argmax(2)` on a `[1, 1, 2048]` BF16 tensor (output of a Linear layer). Over 20
frames (300 argmax calls), **1 returned OOB index 2048** (~0.3% rate). The OOB index is
always exactly `vocab_size` (the dimension being reduced), never higher.

```
[BUG] argmax returned OOB code 2048 for group 4 (vocab_size=2048), clamping to 0
```

Without the application-level clamp workaround, the OOB index is used as an embedding
table index, causing:

```
Memory access fault by GPU node-1 (Agent handle: 0x...) on address 0x...
Reason: Page not present or supervisor privilege.
```

This crashes the GPU driver and requires a full machine reboot (GPU reset does not
recover the display server).

## How it was diagnosed

1. Full synthesis crashed at frame 8 with GPU page fault
2. Added per-operation `into_data()` GPU sync points to the generation loop
3. Narrowed crash to `get_acoustic_embeddings_sum()` — embedding lookup with the argmax result
4. Initially saw `vocab_size=1024` from `lm_heads[0].weight.dims()[0]` (wrong: Burn Linear
   weight is `[d_input, d_output]`, so `dims()[1]=2048` is the actual output dim)
5. With corrected bounds check: only 1 out of 300 argmax calls returns exactly `2048`
6. All other codes are valid `[0, 2047]` — the argmax works correctly 99.7% of the time

## Analysis

### Why 2048 specifically?

The returned index `2048` is exactly the dimension size. For a reduce over 2048 elements,
this is one-past-the-end. The `null_accumulator` for argmax uses `u32::MAX` as the
coordinate sentinel, so `2048` is not a direct sentinel leak. Something produces index
`2048` during the reduce computation.

### Suspected root cause: `plane_max` float round-trip mismatch

The cubecl fix (commit `48e7df46`) changed `plane_max` for BF16 to use `max_bfloat16`,
which promotes to `float` before comparing via `fmaxf`. This is correct for finding the
maximum *value*, but creates a subtle problem in `lowest_coordinate_matching()`:

```rust
// cubek-reduce/src/components/instructions/argmax.rs (reduce function)
let target = plane_max(item);           // (1) Returns BF16 value via max_bfloat16
let coordinate = lowest_coordinate_matching(target, item, coordinate);
                                         // (2) Compares: item.equal(target)
```

```rust
// cubek-reduce/src/components/instructions/utils.rs
pub fn lowest_coordinate_matching<E>(target: Line<E>, item: Line<E>, coordinate: Line<u32>) -> Line<u32> {
    let is_candidate = item.equal(target);  // BF16 equality check
    let candidate_coordinate = select_many(
        is_candidate,
        coordinate,
        Line::empty(line_size).fill(u32::MAX),  // No match → MAX
    );
    plane_min(candidate_coordinate)  // Find lowest matching coordinate
}
```

**The problem**: `max_bfloat16` promotes both operands to `float`, calls `fmaxf`, then
casts the result back to `__hip_bfloat16`. If two BF16 values are very close, `fmaxf` in
float precision might select a value that, when cast back to BF16, doesn't exactly equal
either original input. Then `item.equal(target)` is `false` for ALL lanes — no lane
claims the maximum. All coordinates become `u32::MAX`, and `plane_min(u32::MAX, ...)` =
`u32::MAX`.

This `u32::MAX` coordinate propagates through `choose_argmax` into the accumulator. In
`merge_line`, the final scalar extraction iterates through line elements and returns the
coordinate of the maximum. If the winning coordinate is `u32::MAX`, it gets cast to the
output integer type. Somehow this produces `2048` rather than `u32::MAX` — possibly
through modular arithmetic or truncation in the output write path.

### Alternative hypothesis: coordinate computation off-by-one

The coordinate for parallel-mode reads is computed as:

```rust
// readers/base.rs
coordinate = base_pos * line_size  // base_pos from unit/plane/cube position
```

If the last valid position computes `base_pos * line_size = 2048` due to how the iteration
grid is laid out, that would be one-past-the-end. This could happen if the grid dispatches
one extra work item beyond what's needed.

### Why BF16 only?

- F32 `plane_max` returns an exact element value → `equal()` always finds a match
- BF16 `max_bfloat16` round-trips through float → may not exactly equal any input
- F16 `__hmax` is a native intrinsic that returns an exact input → no round-trip issue
  (but `__hmax` doesn't work for BF16, hence the `max_bfloat16` fix)

## Impact

- **Severity**: Critical — crashes the machine (not just the process)
- **Frequency**: ~0.3% of argmax calls on BF16 `[1, 1, 2048]` tensors
- **Affected operations**: Any `argmax` or `argmin` on BF16 tensors via HIP backend
- **Workaround**: Clamp argmax results `>= dim_size` to 0 in application code

## Fix

Commit `d69b81f`: Replace `item.equal(target)` with `item.greater_equal(target)` in
argmax (and `item.less_equal(target)` in argmin). Since `plane_max(items)` returns a
value `<= max(items)` after BF16 round-trip, `greater_equal` matches exactly the lanes
holding the maximum value — robust against precision mismatches. The
`lowest_coordinate_matching` helper was removed entirely.

Verified: 20 frames (300 argmax calls), zero OOB indices, no crash.

## Relevant source files

| File | Role |
|------|------|
| `cubek-reduce/src/components/instructions/argmax.rs` | `null_accumulator`, `reduce` (calls `plane_max` + `lowest_coordinate_matching`), `choose_argmax`, `merge_line` |
| `cubek-reduce/src/components/instructions/utils.rs` | `lowest_coordinate_matching()` — equality check + `plane_min` on coordinates |
| `cubek-reduce/src/components/readers/base.rs` | Coordinate generation: `fill_coordinate_line()` |
| `cubek-reduce/src/components/readers/parallel.rs` | Parallel reader: coordinate = `(plane_pos * line_size + unit_pos) * line_size` |
| `cubek-reduce/src/routines/plane.rs` | Plane reduce blueprint |
| `cubek-reduce/src/routines/cube.rs` | Cube reduce blueprint |

## Related fixes

1. **cubecl `48e7df46`**: `__hmax`/`__hmin` → `max_bfloat16`/`min_bfloat16` for BF16 on
   HIP. Fixed `plane_max` returning garbage for BF16, but may have introduced the float
   round-trip mismatch that causes this bug.

2. **cubek `8863017`** (Bug 1 above): Account for `line_size_input` in reduce bound
   checks. Does not affect dim=2048 (power of 2, `BoundChecks::None` regardless).

3. **cubek `2f0d61f`**: MMA `can_cast_stage_element()=false` — fixes BF16 matmul
   accumulator truncation. Unrelated to argmax.
