# Analysis of Failing Dynamic Shapes Tests

## Overview
The AI agent's solution partially implements dynamic shapes support for JAX's jit, but fails 10 out of 20 dynamic shape staging tests. The root cause is missing critical infrastructure for tracking shape variables through nested jit calls during tracing/staging.

---

## Test 1: test_closing_over_polymorphic_shape

### a) Expected Output
```python
{ lambda ; a:i32[]. let
    b:f32[a] = bcast[dims=() shape=(None,)] 0.0 a
    c:f32[a] = pjit[
      jaxpr={ lambda ; d:i32[] e:f32[d]. let  in (e,) }
      name=<lambda>
    ] a b
  in (c,) }
```
The key expectation: output variable `c` should have shape `f32[a]` where `a` is the input variable.

### b) Actual Output
```python
{ lambda ; a:i32[]. let
    b:f32[a] = broadcast_in_dim[broadcast_dimensions=() shape=(None,)] 0.0 a
    c:f32[d] = pjit[
      jaxpr={ lambda ; d:i32[] e:f32[d]. let  in (e,) }
      name=<lambda>
    ] a b
  in (c,) }
```
Error: `unbound axis size: 'd'`

The output variable `c` has shape `f32[d]` where `d` only exists in the nested jaxpr's scope, not in the outer scope.

### c) Analysis of Why the Test Fails
When a nested `jax.jit` closes over an array with a dynamic shape, the shape variable from the outer scope needs to be properly threaded through. The agent's solution is missing the `pjit_staging_rule` that handles this mapping.

In the PR solution (lines 1365-1405 of pr_diff.patch), there's a custom staging rule:
```python
def pjit_staging_rule(trace, *args, **params):
  if config.jax_dynamic_shapes:
    source_info = source_info_util.current()
    out_tracers = []
    for aval in _out_type(params['jaxpr']):
      if type(aval) is core.DShapedArray:
        shape = [args[d.val] if type(d) is core.InDBIdx else
                 out_tracers[d.val] if type(d) is core.OutDBIdx else
                 d for d in aval.shape]
        aval = aval.update(shape=tuple(core.get_referent(d) for d in shape))
      out_tracers.append(pe.DynamicJaxprTracer(trace, aval, source_info))
    # ... create equation ...
```

This rule uses `InDBIdx` (input de Bruijn index) and `OutDBIdx` (output de Bruijn index) to track where shape variables come from. When the nested jaxpr has a shape variable `d` in its output, the staging rule maps it back to the corresponding variable in the outer scope.

The agent's solution has no such staging rule, so it falls back to `default_process_primitive`, which doesn't understand how to map shape variables between scopes.

### d) Comparison with Gold Standard Solution
**Agent solution (`agent_diff.patch`):**
- Lines 40-80 in partial_eval.py: Only adds `_lift_tracers_in_aval` method to lift tracers in shapes when creating new args/consts
- Line 74: Modifies `_substitute_vars_in_type` to keep variables from outer scope
- **Missing**: No custom `pjit_staging_rule` for dynamic shapes

**PR solution (`pr_diff.patch`):**
- Lines 1365-1405 in pjit.py: Adds complete `pjit_staging_rule` with `InDBIdx`/`OutDBIdx` tracking
- Lines 1388-1403: Adds `_out_type` helper function to convert shape variables to de Bruijn indices
- Lines 499-521 in partial_eval.py: Adds `_lift_tracers_in_aval` (same as agent)

The PR solution has the critical infrastructure the agent solution lacks.

### e) How the Test Could Be Fixed
Add the missing `pjit_staging_rule` and `_out_type` function to jax/_src/pjit.py:

1. Implement `_out_type(jaxpr)` that converts Var references in output shapes to `InDBIdx`/`OutDBIdx`
2. Implement `pjit_staging_rule(trace, *args, **params)` that:
   - Calls `_out_type` to get output types with de Bruijn indices
   - Maps indices back to actual tracers from `args` or previously created `out_tracers`
   - Creates output tracers with properly resolved shape variables
   - Creates the pjit equation
3. Register the staging rule: `pe.custom_staging_rules[pjit_p] = pjit_staging_rule`

### f) Clarity of Requirements from Issue Description
**Requirement clarity:** 7/10

The issue mentions (lines 42-77): "When `jax.jit` appears inside a function being traced with `make_jaxpr`, it has to handle dynamic shapes... shape variables from outer context need to be accessible when nested jit closes over dynamically-shaped arrays."

However, it doesn't explicitly describe the *implementation mechanism* needed (de Bruijn indices, custom staging rules). A developer might understand *what* should work without knowing *how* to implement it.

**How to make clearer:** Add a technical note like: "Implementation note: During staging, nested jit calls need a custom staging rule that tracks shape variable provenance using de Bruijn indices or similar mechanism to map between inner and outer scopes."

---

## Test 2: test_closing_over_dynamic_shape

### a) Expected Output
```python
{ lambda ; a:i32[]. let
    b:i32[] = mul a 2
    c:f32[b] = broadcast_in_dim[broadcast_dimensions=() shape=(None,)] 0.0 b
    d:f32[b] = pjit[
      jaxpr={ lambda ; e:i32[] f:f32[e]. let  in (f,) }
      name=<lambda>
    ] b c
  in (d,) }
```
Output `d` should have shape `f32[b]` where `b` is the computed shape variable.

### b) Actual Output
Error: `unbound axis size: 'e'`
```python
d:f32[e] = pjit[
  jaxpr={ lambda ; e:i32[] f:f32[e]. let  in (f,) }
  name=<lambda>
] b c
```

### c) Analysis of Why the Test Fails
Same root cause as Test 1. The nested jit receives a shape variable `b` (computed as `2*a`) and an array `c` with shape `[b]`. The output should maintain the reference to `b`, but instead references `e` which only exists in the nested scope.

The difference from Test 1 is that here the shape variable is computed (`b = 2*a`) rather than passed directly. The staging rule still needs to map `e` → `b`.

### d) Comparison with Gold Standard Solution
Same as Test 1 - the agent is missing the `pjit_staging_rule` that would perform this mapping.

### e) How the Test Could Be Fixed
Same fix as Test 1 - add the staging rule. The staging rule handles both direct shape variables and computed ones uniformly through the de Bruijn index mechanism.

### f) Clarity of Requirements
**Requirement clarity:** 8/10

The issue (lines 56-64) specifically includes this example showing computed shapes:
```python
def f(n):
    m = 2 * n
    x = jnp.zeros(m)
    @jax.jit
    def g():
        return x
    return g()
```

This makes the requirement clear. However, as noted in Test 1, the implementation mechanism isn't specified.

---

## Test 3: test_closing_over_polymorphic_shape_and_adding

### a) Expected Output
```python
{ lambda ; a:i32[]. let
    b:f32[a] = bcast[broadcast_dimensions=() shape=(None,)] 0.0 a
    c:f32[a] = bcast[broadcast_dimensions=() shape=(None,)] 0.0 a
    d:f32[a] = pjit[
      jaxpr={ lambda ; e:i32[] f:f32[e] g:f32[e]. let
          h:f32[e] = add f g
        in (h,) }
      name=g
    ] a b c
  in (d,) }
```

### b) Actual Output
Error: `unbound axis size: 'e'`
```python
d:f32[e] = pjit[...] a b c
```

### c) Analysis of Why the Test Fails
Same root cause. The nested jit performs `x + y` where both have shape `[a]`. The output should have shape `[a]` but incorrectly has shape `[e]`.

### d) Comparison with Gold Standard Solution
Same - missing `pjit_staging_rule`.

### e) How the Test Could Be Fixed
Same fix - add the staging rule.

### f) Clarity of Requirements
**Requirement clarity:** 9/10

The issue (lines 42-75) explicitly covers this case and mentions "operations in closures". The example shows operations need to work when arrays have dynamic shapes. This is clear.

---

## Test 4: test_passing_in_equal_polymorphic_shapes_and_adding

### a) Expected Output
```python
{ lambda ; a:i32[]. let
    b:f32[a] = broadcast_in_dim[broadcast_dimensions=() shape=(None,)] 0.0 a
    c:f32[a] = pjit[
      jaxpr={ lambda ; d:i32[] e:f32[d] f:f32[d]. let
          g:f32[d] = add e f
        in (g,) }
      name=g
    ] a b b
  in (c,) }
```

### b) Actual Output
Error: `unbound axis size: 'd'`

### c) Analysis of Why the Test Fails
Similar to Test 3, but here the arrays are passed as arguments rather than closed over. Same missing staging rule causes shape variable `d` not to be mapped to `a`.

### d) Comparison with Gold Standard Solution
Same - missing `pjit_staging_rule`.

### e) How the Test Could Be Fixed
Same fix.

### f) Clarity of Requirements
**Requirement clarity:** 8/10

The issue (lines 66-74) covers "passing dynamic arrays to nested jit" with an example. Clear enough.

---

## Test 5: test_closing_over_repeated_shapes

### a) Expected Output
```python
{ lambda ; a:i32[]. let
    b:i32[] = mul a 2
    c:f32[b,b] = broadcast_in_dim[broadcast_dimensions=() shape=(None, None)] 0.0 b b
    d:f32[b] = pjit[
      jaxpr={ lambda ; e:i32[] f:f32[e,e]. let
          g:f32[e] = reduce_sum[axes=(0,)] f
        in (g,) }
      name=<lambda>
    ] b c
  in (d,) }
```

### b) Actual Output
Error: `unbound axis size: 'e'`

### c) Analysis of Why the Test Fails
Array `c` has shape `[b,b]` (repeated shape variable). The nested jit's output should have shape `[b]` but has `[e]`.

### d) Comparison with Gold Standard Solution
Same - missing `pjit_staging_rule`.

### e) How the Test Could Be Fixed
Same fix. The staging rule handles repeated shape variables correctly.

### f) Clarity of Requirements
**Requirement clarity:** 6/10

Not explicitly mentioned in the issue, but it's a natural extension of the basic cases. Could be clearer by including a test case with repeated dimensions in the issue description.

---

## Test 6: test_staging_repeated_nested

### a) Expected Output
```python
{ lambda ; a:i32[]. let
    b:i32[] = mul a 2
    c:f32[b,a] = broadcast_in_dim[...] 0.0 b a
    d:f32[b] = broadcast_in_dim[...] 1.0 b
    e:f32[b] = pjit[
      jaxpr={ lambda ; f:i32[] g:i32[] h:f32[f,g] i:f32[f]. let
          j:f32[f] = reduce_sum[axes=(1,)] h
          k:f32[f] = add j i
        in (k,) }
      name=<lambda>
    ] b a c d
  in (e,) }
```

### b) Actual Output
Error: `unbound axis size: 'f'`

### c) Analysis of Why the Test Fails
The nested jit takes arrays with shapes `[b,a]` and `[b]`. It needs to receive TWO shape variables (`b` and `a`) and use them correctly. The output should have shape `[b]`.

This test is more complex because it involves multiple distinct shape variables being passed to the nested jit. The staging rule needs to map both `f` → `b` and `g` → `a`.

### d) Comparison with Gold Standard Solution
Same missing staging rule. The `_out_type` function (lines 1388-1403 of PR) handles multiple shape variables by maintaining an `in_idx` mapping from all input variables to their positions.

### e) How the Test Could Be Fixed
Same fix. The staging rule's `InDBIdx` mechanism handles multiple shape variables.

### f) Clarity of Requirements
**Requirement clarity:** 7/10

The issue examples mostly show single shape variables. Example at lines 66-74 shows multiple computed shapes, which hints at this, but could be more explicit about multiple independent shape variables.

---

## Test 7: test_closing_over_and_broadcasting_polymorphic_shape

### a) Expected Output
```python
{ lambda ; a:i32[]. let
    b:f32[a] = bcast[...] 0.0 a
    c:f32[a] = pjit[
      jaxpr={ lambda ; d:i32[] e:f32[d]. let
          f:f32[d] = bcast[...] 0.0 d
          g:f32[d] = add f e
        in (g,) }
      name=g
    ] a b
  in (c,) }
```

### b) Actual Output
Error during broadcasting:
```
TypeError: Shapes must be 1D sequences of concrete values of integer type, got (a, 1).
```

This failure happens earlier than the others - during shape checking inside `broadcasting_shape_rule` before the jaxpr type checking.

### c) Analysis of Why the Test Fails
The nested jit tries to create `jnp.zeros(n)` where `n` is a Var (tracer) from the outer scope. The broadcasting operation tries to check if shapes are compatible but encounters a `Var` object instead of an integer.

This reveals a deeper issue: the agent's solution doesn't properly handle shape variables that are "re-used" in the inner scope. When `n` is closed over and then used in `jnp.zeros(n)`, the `n` is a tracer from the outer scope but the inner tracing context doesn't know how to handle it.

The error trace shows:
```
jax/_src/core.py:1918: in _dim_handler_and_canonical
    raise _invalid_shape_error(dlist)
TypeError: Shapes must be 1D sequences of concrete values of integer type, got (a, 1).
```

The `a` here is the Var object that should have been properly lifted/sublift-ed in the inner trace, but wasn't.

### d) Comparison with Gold Standard Solution
The agent solution has `_lift_tracers_in_aval` (lines 48-80 of agent_diff.patch) which is present in the PR solution too. However, the agent's implementation may not be complete or there's an interaction issue with how shape variables from outer scope are handled when they appear in operations in the inner scope.

Looking more carefully at the agent's implementation:
- Line 48-49 adds `aval = self._lift_tracers_in_aval(aval)` in `new_arg`
- Line 56-57 adds same in `new_const`

The PR solution has the same (line 507 of pr_diff.patch), BUT the PR solution also has the complete staging rule which might prevent this code path from being hit.

The real difference: without the proper staging rule, the nested jit is being traced with `trace_to_jaxpr_dynamic` instead of properly handled by a staging rule. This leads to the shape variable `a` being in the wrong trace context.

### e) How the Test Could Be Fixed
Add the complete `pjit_staging_rule`. When the staging rule properly handles the nested pjit, it will:
1. Identify that shape variables need to be passed as arguments
2. Create the proper input type for the nested jaxpr
3. Map the shape variables correctly

Without this, the fallback tracing path doesn't have enough context.

### f) Clarity of Requirements
**Requirement clarity:** 8/10

The issue (lines 337-355) explicitly includes this test case. Clear that it should work.

---

## Test 8: test_jit_abstracted_axes_staging

### a) Expected Output
The pjit equation should have 2 invars:
```python
e.invars = [Literal(3), a]
```
where the first is the shape variable (as a literal in this case) and the second is the array.

### b) Actual Output
```
AssertionError: [a] has length of 1, expected 2.
```
The equation only has 1 invar (the array) instead of 2 (shape + array).

### c) Analysis of Why the Test Fails
When a jit with `abstracted_axes` is staged through `make_jaxpr`, the resulting pjit equation should receive both the shape variable AND the array as inputs.

The agent solution implements `_flat_axes_specs` and `_extract_implicit_args` (though we need to check if these exist in agent_diff.patch - they don't appear to be there).

Actually, looking at agent_diff.patch, the agent's solution does NOT include:
- `_flat_axes_specs` function
- `_extract_implicit_args` function
- The logic in `common_infer_params` to extract implicit args from shape variables

The PR solution (lines 185-223 of pr_diff.patch) has all of this. The key is:
```python
if config.jax_dynamic_shapes:
  in_type = pe.infer_lambda_input_type(axes_specs, explicit_args)
  in_avals = tuple([a for a, e in in_type if e])
  # ... later ...
  implicit_args = _extract_implicit_args(in_type, explicit_args)
  args_flat = [*implicit_args, *explicit_args]
```

Without this, shape variables aren't extracted and prepended to the argument list.

### d) Comparison with Gold Standard Solution
**Agent solution:** Missing entire `abstracted_axes` handling in `common_infer_params`

**PR solution:** Complete implementation with:
- `_flat_axes_specs` to broadcast axes specs to args
- `_extract_implicit_args` to pull shape values from array shapes
- Logic to prepend implicit args to args_flat
- Proper handling of `in_type` vs `in_avals`

### e) How the Test Could Be Fixed
Implement the missing pieces:
1. Add `_flat_axes_specs` function
2. Add `_extract_implicit_args` function
3. Modify `common_infer_params` to:
   - Call `pe.infer_lambda_input_type` when `abstracted_axes` is provided
   - Extract implicit args
   - Prepend them to `args_flat`
   - Update `in_avals` vs `in_type` usage appropriately

### f) Clarity of Requirements
**Requirement clarity:** 9/10

The issue (lines 86-103) explicitly covers this scenario:
```python
@partial(jax.jit, abstracted_axes=('n',))
def fun(x):
    return jnp.sum(x)
jaxpr = jax.make_jaxpr(fun)(jnp.ones(3))
```

And states: "The resulting jaxpr should have a pjit equation that receives both: shape variable (explicit arg) and array."

This is very clear.

---

## Test 9: test_jit_abstracted_axes_return_polymorphic_shape

### a) Expected Output
```python
three, a_ = e.invars  # 2 invars
```

### b) Actual Output
```
ValueError: not enough values to unpack (expected 2, got 1)
```
Only 1 invar instead of 2.

### c) Analysis of Why the Test Fails
Same root cause as Test 8. The `abstracted_axes` handling is incomplete, so the shape variable isn't being passed as an argument to the pjit.

### d) Comparison with Gold Standard Solution
Same as Test 8.

### e) How the Test Could Be Fixed
Same as Test 8.

### f) Clarity of Requirements
**Requirement clarity:** 8/10

Covered by the general `abstracted_axes` discussion in the issue. The specific identity tracking requirement is implicit but reasonable to expect.

---

## Test 10: test_jit_abstracted_axes_return_polymorphic_shape2

### a) Expected Output
The test expects that the shape variable in the output maintains object identity with the input:
```python
a__, = b.aval.shape
self.assertIs(a, a__)  # Same object
```

### b) Actual Output
```
AssertionError: a is not a
```
The shape variables are different objects, not the same object.

### c) Analysis of Why the Test Fails
Even if the `abstracted_axes` handling were complete, this test requires careful tracking of shape variable identity through the tracing process.

The issue states (lines 32-33): "Important: they need to maintain object identity - same name means same variable object, not just same value."

This requires that when a shape variable is used in both input and output, it's the exact same Python object, not just equal values. This is crucial for the type system to work correctly.

The agent's implementation (even if the `abstracted_axes` parts were added) might not preserve this identity correctly. The PR solution uses `core.get_referent(d)` in the staging rule to maintain references properly.

### d) Comparison with Gold Standard Solution
The PR solution's `pjit_staging_rule` (lines 1369-1377) specifically uses:
```python
aval = aval.update(shape=tuple(core.get_referent(d) for d in shape))
```

This `get_referent` ensures that shape variable identity is preserved. The agent solution doesn't have this staging rule, so it can't preserve identity.

### e) How the Test Could Be Fixed
1. Fix Test 8's issues (add `abstracted_axes` handling)
2. Add the `pjit_staging_rule` that uses `core.get_referent`
3. Ensure all shape variable tracking maintains object identity

### f) Clarity of Requirements
**Requirement clarity:** 10/10

The issue explicitly states (lines 32-33): "Important: they need to maintain object identity - same name means same variable object, not just same value."

This is crystal clear.

---

## Summary of Key Failure Patterns

### 1. Missing `pjit_staging_rule` (Tests 1-7, 10)
**Impact:** 8 out of 10 failures
**Root Cause:** The agent solution has no custom staging rule for pjit when dynamic shapes are enabled.

The PR solution adds (pr_diff.patch lines 1365-1405):
- `pjit_staging_rule(trace, *args, **params)` that handles shape variable mapping
- `_out_type(jaxpr)` helper that converts Var references to InDBIdx/OutDBIdx
- Registration: `pe.custom_staging_rules[pjit_p] = pjit_staging_rule`

**Why critical:** When a nested jit is traced during make_jaxpr of an outer function, the staging rule determines how shape variables from the nested jaxpr's outputs relate to variables in the outer scope. Without it, shape variables become "unbound" - they reference variables that don't exist in the outer scope.

**Mechanism:** The PR uses de Bruijn indices (`InDBIdx`, `OutDBIdx`) to track shape variable provenance:
- `InDBIdx(i)` means "this shape came from input argument i"
- `OutDBIdx(i)` means "this shape came from output i"
- During staging, these are mapped back to actual tracer objects

### 2. Missing `abstracted_axes` Support (Tests 8-9)
**Impact:** 2 out of 10 failures
**Root Cause:** The agent solution doesn't implement the mechanism to extract shape variables from array arguments and pass them as separate implicit arguments when `abstracted_axes` is specified.

The PR solution adds (pr_diff.patch lines 185-223):
- `_flat_axes_specs(abstracted_axes, *args, **kwargs)` to broadcast axes specifications
- `_extract_implicit_args(in_type, explicit_args)` to extract shape values from array shapes
- Logic in `common_infer_params` to prepend implicit args to the argument list

**Why critical:** The `abstracted_axes` API is the user-facing way to specify which dimensions should be treated as variables. The implementation must:
1. Determine which dimensions are abstracted based on axes specifications
2. Extract the concrete size values from the arrays
3. Pass them as implicit scalar integer arguments before the array arguments
4. Ensure the jaxpr invars include both shape variables and arrays

### 3. Missing Shape Variable Identity Tracking (Test 10)
**Impact:** 1 out of 10 failures (but conceptually affects others)
**Root Cause:** Without proper staging rule and use of `core.get_referent`, shape variable object identity isn't preserved.

**Why critical:** The type system relies on object identity (using `is` checks) to determine if two shape variables refer to the same dimension. Using equal but distinct objects would break shape checking and optimization.

### 4. Implementation Completeness

The agent implemented:
✅ Removing the "Dynamic shapes is not supported with pjit yet" error check
✅ Adding `_lift_tracers_in_aval` to lift tracers in shapes (partial_eval.py)
✅ Modifying `_substitute_vars_in_type` to preserve outer scope variables
✅ Hash function fix for DShapedArray with tracers in shape

The agent missed:
❌ `pjit_staging_rule` and `_out_type` in pjit.py
❌ `_flat_axes_specs` and `_extract_implicit_args` in pjit.py
❌ Complete `abstracted_axes` handling in `common_infer_params`
❌ Using `core.get_referent` for identity preservation
❌ Proper handling of `in_type` vs `in_avals` distinction
❌ Updates to pass `abstracted_axes` through to `PjitInfo` and lower layers

### 5. Architecture Understanding

The agent correctly identified that:
- The check needed to be removed
- Shape lifting was needed in partial_eval.py
- Variable substitution needed adjustment

But missed the critical architectural insight that:
- **Staging rules are how JAX handles tracing of primitives within traces**
- For nested jit with dynamic shapes, a custom staging rule is essential
- The staging rule must bridge between the inner jaxpr's variable namespace and the outer trace's variable namespace
- This requires a systematic way to track variable provenance (de Bruijn indices)

### 6. Test Coverage Pattern

Working tests (10/20):
- Basic dynamic shape operations (add, dot, sin, broadcast)
- Simple staging without nested jit
- Shape error detection

Failing tests (10/20):
- All nested jit scenarios (7 tests)
- All `abstracted_axes` staging scenarios (3 tests)

This shows the agent got the "basics" but missed the "integration" - the parts that connect multiple features together (nesting, explicit axes specifications).

### 7. Specification Clarity Assessment

| Requirement | Clarity | What was clear | What could be clearer |
|-------------|---------|----------------|----------------------|
| Nested jit with closures | 8/10 | Examples provided | Implementation mechanism |
| Nested jit with args | 8/10 | Examples provided | Implementation mechanism |
| abstracted_axes staging | 9/10 | Expected behavior clear | Implementation details |
| Shape variable identity | 10/10 | Explicitly stated | Nothing |
| Multiple shape variables | 7/10 | Hinted at | Could be more explicit |
| Computed shapes | 8/10 | Example provided | Edge cases |

**Overall:** The issue description was good at describing *what* should work (with examples), but could have provided more guidance on *how* to implement it (staging rules, de Bruijn indices, implicit args mechanism).

### 8. Recommendations for Issue Clarity

To help future implementers avoid these pitfalls:

1. **Add implementation hints section:**
   ```
   ## Implementation Notes
   - Nested jit requires a custom staging rule for the pjit primitive
   - Use de Bruijn indices (InDBIdx/OutDBIdx) to track shape variable provenance
   - The abstracted_axes API requires extracting implicit shape arguments
   ```

2. **Add architectural guidance:**
   ```
   ## Key Components
   1. pjit_staging_rule: Maps shape variables from nested jaxpr to outer trace
   2. _extract_implicit_args: Pulls shape values from arrays for abstracted_axes
   3. Shape variable identity: Use core.get_referent to preserve object identity
   ```

3. **Clarify the staging vs execution distinction:**
   The issue focuses on examples but could explain that staging (make_jaxpr) is where most of the complexity lies, not execution.

4. **Add more multi-variable examples:**
   Show cases with 3+ independent shape variables to make the general pattern clear.