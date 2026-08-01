# Fix BF16 Attention Softmax Precision

## Goal

BF16 attention currently stores softmax probabilities in BF16 (`SoftmaxLhs = bf16`),
truncating F32 accumulator values at tile boundaries. This causes ~1% error per
softmax element that compounds across autoregressive transformer steps.

Fix: change `SoftmaxLhs` to `f32` for BF16 on non-macOS, so softmax probabilities
stay in F32 throughout the attention kernel (matching Flash Attention 2 behavior).

## Step 1: Add BF16 test module

The existing tests in `crates/cubek-attention/tests/attention/mod.rs` have `f16_ty`
and `f32_ty` modules but no `bf16_ty`. Add one to each strategy block (`unit` and
`blackbox_accelerated`):

```rust
mod bf16_ty {
    use super::*;
    use cubecl::frontend::CubePrimitive;
    use cubek_attention::definition::AttentionGlobalTypes;

    fn global_dtypes<R: Runtime>(client: &ComputeClient<R>) -> AttentionGlobalTypes {
        AttentionGlobalTypes::from_single_float_dtype(
            half::bf16::as_type_native_unchecked(),
            AttentionGlobalTypes::mask_dtype(client),
        )
    }

    include!("blueprint_tests.rs");
    include!("selector_tests.rs");
}
```

Also update `launcher.rs` line 114 — the `AttentionElems::from_global_types` call
hardcodes `half::f16` as the half type. This needs to be derived from the problem's
global dtype instead, or BF16 tests will compute wrong epsilon values.

Run the tests to establish the BF16 baseline:
```bash
cargo test -p cubek-attention --features tests -- bf16_ty
```

If any tests fail, the epsilon tolerance may need adjusting for BF16 (BF16 has
fewer mantissa bits than F16: 7 vs 10, so expect larger errors).

## Step 2: Change SoftmaxLhs to f32

In `crates/cubek-attention/src/definition/spec.rs` line 151, change:

```rust
// Before (line 151):
    type SoftmaxLhs = bf16;

// After:
    type SoftmaxLhs = f32;
```

This single change propagates through:
- Score matmul output → stored in F32 (not truncated to BF16)
- Softmax exp/max/sum → computed on F32 values
- Value matmul LHS → F32 probabilities x BF16 values → F32 accumulator

## Step 3: Fix compilation

The type change may cause compile errors if:
- Tile allocation assumes SoftmaxLhs matches input dtype
- Value matmul requires matching LHS/RHS types
- Shared memory sizing is hardcoded to input element size

Fix whatever breaks. The `f32_ty` tests already work with F32 SoftmaxLhs, so the
infrastructure supports it — it's mainly a matter of the type plumbing for BF16
inputs with F32 intermediates.

## Step 4: Verify BF16 tests pass

```bash
cargo test -p cubek-attention --features tests -- bf16_ty
```

The BF16 tests should now pass with tighter epsilon than before (since softmax
probabilities are now F32-precise). If they pass with the same epsilon, that's
fine — the improvement shows up in autoregressive compounding, not single-pass
attention.

## Key files

| File | What to change |
|------|---------------|
| `crates/cubek-attention/src/definition/spec.rs:146-162` | `SoftmaxLhs = bf16` → `f32` |
| `crates/cubek-attention/tests/attention/mod.rs` | Add `bf16_ty` test modules |
| `crates/cubek-attention/tests/attention/launcher.rs:114` | Fix hardcoded `f16` half type |
