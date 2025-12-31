# Test Failure Analysis

This analysis examines why the AI agent's solution fails on 7 dynamic shape tests, comparing it to the gold standard PR solution.

## Core Issue Summary

The AI agent's solution attempts to handle dynamic shapes by:
1. Detecting tracers in shapes and extracting them to implicit inputs
2. Converting shapes to use DBIdx references
3. Using `pe.trace_to_jaxpr_dynamic2` when dynamic shapes are detected

However, it fails to properly handle the **staging** of pjit primitives with abstracted_axes. When a `jax.jit` with `abstracted_axes` is staged (i.e., called within a `make_jaxpr`), the shape variables need to be explicitly passed as arguments to the pjit equation, but the agent's solution doesn't do this correctly.

---

## Failing Test #1: test_jit_abstracted_axes_staging

**Location:** tests/dynamic_api_test_oracle.py:440

### a) Expected Output

When staging a jit with `abstracted_axes=('n',)`, the pjit equation should receive TWO inputs:
1. The shape variable (as a Literal with value 3)
2. The array argument

Expected jaxpr structure:
```
{ lambda ; a:f32[3]. let
    b:f32[] = pjit[
      jaxpr={ lambda ; c:i32[] d:f32[c]. let
          e:f32[] = reduce_sum[axes=(0,)] d
        in (e,) }
      name=f
    ] 3 a      # <-- TWO invars: literal 3 and array a
  in (b,) }
```

### b) Actual Output

The pjit equation only receives ONE input (the array):
```
{ lambda ; a:f32[3]. let
    b:f32[] = pjit[
      jaxpr={ lambda ; c:f32[3]. let d:f32[] = reduce_sum[axes=(0,)] c in (d,) }
      name=f
    ] a       # <-- Only ONE invar: array a
  in (b,) }
```

The test fails at line 457:
```python
self.assertLen(e.invars, 2)
AssertionError: [a] has length of 1, expected 2.
```

### c) Analysis of Why Test Fails

The agent's solution creates jaxprs with implicit shape inputs correctly, but when those jaxprs are staged (put into a pjit equation within an outer jaxpr), it doesn't properly pass the shape variables as explicit arguments.

The issue is in the `pjit_staging_rule` function. The agent's version (lines 1454-1509 of agent_diff.patch) checks for `has_shape_vars` (Vars in output shapes), but this doesn't address the case where the **input** to the pjit has abstracted axes.

The gold standard solution (lines 369-386 of pr_diff.patch) adds a new `elif config.jax_dynamic_shapes:` branch that:
1. Calls `_out_type()` to convert the inner jaxpr's output type from Vars to DBIdx references
2. Creates output tracers with proper shape references using InDBIdx/OutDBIdx
3. Creates the pjit equation with ALL args (including implicit shape inputs)

The key difference: The gold standard properly handles the calling convention where shape variables are explicit arguments at the jaxpr level but implicit at the Python level.

### d) Comparison with Gold Standard Solution

**Agent Solution Issues:**
- Line 1460-1464: Only checks `has_shape_vars` in output avals
- Doesn't handle the case where args themselves have dynamic shapes needing shape variables
- The inline branch (lines 1427-1452) tries to extract implicit args but this is for the `inline=True` case, not general staging

**Gold Standard Solution:**
- Adds `elif config.jax_dynamic_shapes:` branch for all dynamic shape staging
- Uses `_out_type()` helper to properly convert Var references to DBIdx
- Properly reconstructs output avals with references to input tracers
- Always includes shape variables in the pjit equation's invars when dynamic shapes are present

### e) How to Fix

The agent solution needs to:

1. Add a proper `elif config.jax_dynamic_shapes:` branch in `pjit_staging_rule` (before the final `else`)
2. Implement the `_out_type()` helper function that converts inner jaxpr Vars to DBIdx references
3. When creating the pjit equation, ensure ALL arguments (including shape variables) are passed as invars
4. The shape variables should come from the args being traced - they're already there as tracers in the shapes

Specifically, when `jit(f, abstracted_axes=('n',))` is called during tracing:
- The inner jaxpr will have invars like `[n:i32[], x:f32[n]]`
- During staging, we need to pass BOTH `n` and `x` as arguments to the pjit primitive
- The `n` comes from the shape of `x` during the outer trace

### f) Requirement Clarity in Issue Description

The issue description at lines 86-104 states:

> When a jit with `abstracted_axes` gets staged through `make_jaxpr`:
> The resulting jaxpr should have a pjit equation that receives both: shape variable (explicit arg) and array.

This requirement IS clear, with explicit examples showing the expected jaxpr structure. However, the description could have been more explicit about:
1. The distinction between the inline case vs the normal staging case
2. How shape variables need to be extracted from traced arrays' shapes
3. The role of DBIdx vs Var in the type system

---

## Failing Test #2: test_jit_abstracted_axes_staging2

**Location:** tests/dynamic_api_test_oracle.py:469

### a) Expected Output

When a jit with `abstracted_axes` is called with a computed shape `n + n`, the pjit equation should receive the computed shape variable:

```
{ lambda ; a:i32[]. let
    b:i32[] = add a a
    c:f32[b] = broadcast_in_dim[...] 1.0 b
    d:f32[] = pjit[
      jaxpr={ lambda ; e:i32[] f:f32[e]. let
          g:f32[] = reduce_sum[axes=(0,)] f
        in (g,) }
      name=fun
    ] b c      # <-- Should have both b (shape) and c (array)
  in (d,) }
```

### b) Actual Output

The test fails with a JaxprTypeError:
```
jax._src.core.JaxprTypeError: Call primitive pjit with 1 operands cannot call jaxpr with 2 inputs
```

The pjit equation is created with only 1 operand (c) but the inner jaxpr expects 2 inputs (e, f).

### c) Analysis of Why Test Fails

This is the same root cause as test #1, but it's more severe here because:
1. The shape variable `b` is computed (`2 * n`) rather than being a direct input
2. The agent's solution completely fails to pass `b` as an argument to pjit
3. The type checker catches this as an error because the pjit primitive is called with 1 arg but its jaxpr expects 2

The agent's `_avals_to_input_type` function (lines 74-108 of agent_diff.patch) extracts tracers from shapes, but this only works when creating a NEW jaxpr. When STAGING an existing jaxpr (one that already has shape variables as invars), we need to explicitly pass those shape variables from the outer context.

### d) Comparison with Gold Standard Solution

The gold standard's `_extract_implicit_args` function (lines 185-218 of pr_diff.patch) properly:
1. Takes the `in_type` which describes which args are implicit (shape vars) vs explicit (arrays)
2. Extracts the shape tracers from explicit args' shapes
3. Returns the implicit args in the correct order

This function is called in `common_infer_params` to convert from user-level calling convention (just arrays) to jaxpr-level calling convention (shape vars + arrays).

### e) How to Fix

The agent needs to:
1. When staging a pjit with dynamic shapes, check the inner jaxpr's `in_type` or invar count
2. If the inner jaxpr expects more invars than args provided, extract shape tracers from the args' shapes
3. Pass all required arguments (implicit shape vars + explicit arrays) to the pjit equation

This is what the gold standard does with its `_extract_implicit_args` logic and proper `in_type` tracking.

### f) Requirement Clarity

The issue description provides an example of this scenario at lines 55-63:
```python
def f(n):
    m = 2 * n
    x = jnp.zeros(m)
    ...
```

It could have been clearer that:
- Computed shapes (like `m = 2 * n`) become variables in the jaxpr
- These variables must be passed as arguments when the jit is staged
- The staging rule needs to extract these from the shapes of arrays being passed

---

## Failing Test #3: test_jit_abstracted_axes_staging3

**Location:** tests/dynamic_api_test_oracle.py:499

### a) Expected Output

When BOTH the outer make_jaxpr and inner jit have `abstracted_axes`, the shape variable from the outer context should be passed to the pjit:

```
{ lambda ; a:i32[] b:f32[a]. let
    c:f32[] = pjit[
      jaxpr={ lambda ; d:i32[] e:f32[d]. let
          f:f32[] = reduce_sum[axes=(0,)] e
        in (f,) }
      name=sum
    ] a b      # <-- Should pass BOTH a (from outer) and b
  in (c,) }
```

### b) Actual Output

Same JaxprTypeError as test #2:
```
jax._src.core.JaxprTypeError: Call primitive pjit with 1 operands cannot call jaxpr with 2 inputs
```

Only `b` is passed to pjit, not `a`.

### c) Analysis of Why Test Fails

This test combines abstracted_axes at two levels:
1. Outer: `make_jaxpr(f, abstracted_axes=('n',))` - creates shape var `a`
2. Inner: `jit(jnp.sum, abstracted_axes=('n',))` - expects shape var as input

The agent's solution fails because:
- The outer make_jaxpr correctly creates `a` and `b` as invars
- But when staging the inner jit, it doesn't recognize that `a` needs to be passed
- The shape variable `a` is in the shape of `b` (`b:f32[a]`), but the agent doesn't extract it

### d) Comparison with Gold Standard Solution

The gold standard's approach properly handles this through:
1. `infer_lambda_input_type` (used in make_jaxpr) which handles outer abstracted_axes
2. `_extract_implicit_args` which extracts shape vars from args' shapes
3. The staging rule that uses `_out_type` and properly threads shape variables through

The key is that shape variables flow through the shapes of traced values, and the staging rule must extract them.

### e) How to Fix

When creating a pjit equation during staging:
1. Check if the inner jaxpr has implicit inputs (len(jaxpr.invars) > len(args))
2. Extract the missing shape variables from the shapes of the provided args
3. Prepend these shape variables to the args when creating the equation

The gold standard does this systematically through `in_type` tracking.

### f) Requirement Clarity

The issue description shows this pattern at lines 96-99:
```python
f = jax.jit(jnp.sum, abstracted_axes=('n',))
jaxpr = jax.make_jaxpr(f, abstracted_axes=('n',))(jnp.arange(3.))
```

The requirement is clear but could emphasize:
- Shape variables from outer context must be threaded through to inner jit
- They're accessible via the shapes of traced arrays
- The staging rule is responsible for this threading

---

## Failing Test #4: test_jit_abstracted_axes_return_polymorphic_shape

**Location:** tests/dynamic_api_test_oracle.py:523

### a) Expected Output

When a jit returns an array with polymorphic shape, the pjit equation should receive the shape variable:

```
{ lambda ; a:i32[3]. let
    b:i32[3] = pjit[
      jaxpr={ lambda ; c:i32[] d:i32[c]. let  in (d,) }
      name=<lambda>
    ] 3 a      # <-- Should have 3 (shape) and a (array)
  in (b,) }
```

### b) Actual Output

The test fails when trying to unpack invars:
```python
three, a_ = e.invars
ValueError: not enough values to unpack (expected 2, got 1)
```

Only 1 invar is present instead of 2.

### c) Analysis of Why Test Fails

Same root cause as previous tests. The jit has `abstracted_axes=('n',)`, so its inner jaxpr has shape variable as first invar. During staging, this should result in passing both the shape (literal 3) and the array.

The agent's solution doesn't extract the shape variable when creating the pjit equation.

### d) Comparison with Gold Standard Solution

The gold standard ensures that when `config.jax_dynamic_shapes` is true:
- The pjit equation gets ALL inputs needed by the inner jaxpr
- Shape variables are included based on the inner jaxpr's signature
- These are extracted from the concrete shapes/values being passed

### e) How to Fix

Implement proper shape variable extraction in the staging rule as described in previous tests.

### f) Requirement Clarity

The requirement is clear from the expected jaxpr comments in the test. The issue description covers this at lines 86-104.

---

## Failing Test #5: test_passing_in_equal_polymorphic_shapes_and_adding

**Location:** tests/dynamic_api_test_oracle.py:290

### a) Expected Output

When passing two arrays with the same dynamic shape to a nested jit:

```
{ lambda ; a:i32[]. let
    b:f32[a] = broadcast_in_dim[...] 0.0 a
    c:f32[a] = pjit[
      jaxpr={ lambda ; d:i32[] e:f32[d] f:f32[d]. let
          g:f32[d] = add e f
        in (g,) }
      name=g
    ] a b b      # <-- Should pass shape var a, then both arrays
  in (c,) }
```

### b) Actual Output

JaxprTypeError:
```
Call primitive pjit with 2 operands cannot call jaxpr with 3 inputs
```

The pjit is called with 2 operands (b, b) but the inner jaxpr expects 3 (d, e, f).

### c) Analysis of Why Test Fails

The inner jit `g(x, y)` closes over nothing, so it should receive:
- The shape variable (implicit first arg in the jaxpr calling convention)
- Both array arguments

The agent only passes the two arrays, missing the shape variable.

This is particularly interesting because BOTH arrays have the same shape variable `a` in their types. The system must recognize that `a` needs to be passed once, not twice.

### d) Comparison with Gold Standard Solution

The gold standard's `_extract_implicit_args` (lines 185-218 of pr_diff.patch) handles this by:
1. Using the `in_type` to determine which positions are implicit (shape vars)
2. Extracting shape tracers from explicit args
3. Using `core.same_referent` to ensure the same shape variable isn't duplicated
4. Returning the implicit args in order

This ensures that when two arrays share a shape dimension, the shape variable is extracted once and placed in the correct position.

### e) How to Fix

Implement shape variable extraction that:
1. Identifies which invars of the inner jaxpr are shape variables (implicit inputs)
2. Extracts these from the shapes of the provided arrays
3. Handles the case where multiple arrays share the same shape dimension
4. Constructs the full argument list (implicit + explicit) for the pjit equation

### f) Requirement Clarity

The issue description doesn't have an explicit example of this exact scenario, though it mentions at lines 27-28:
> Shared names mean matching dimensions.

It could be clearer that:
- When staging, shape variables must be extracted from array shapes
- Shared shape dimensions result in ONE shape variable being passed
- The staging rule is responsible for this deduplication

---

## Failing Test #6: test_staging_repeated_nested

**Location:** tests/dynamic_api_test_oracle.py:398

### a) Expected Output

When a nested jit receives arrays with multiple shape dimensions:

```
{ lambda ; a:i32[]. let
    b:i32[] = mul 2 a
    c:f32[b,a] = broadcast_in_dim[...] 0.0 b a
    d:f32[b] = broadcast_in_dim[...] 0.0 b
    e:f32[b] = pjit[
      jaxpr={ lambda ; f:i32[] g:i32[] h:f32[f,g] i:f32[f]. let
          j:f32[f] = reduce_sum[axes=(1,)] h
          k:f32[f] = add j i
        in (k,) }
      name=<lambda>
    ] b a c d      # <-- Should pass FOUR args: b, a, c, d
  in (e,) }
```

### b) Actual Output

JaxprTypeError:
```
Call primitive pjit with 2 operands cannot call jaxpr with 4 inputs
```

Only `c` and `d` (the arrays) are passed, missing `b` and `a` (the shape variables).

### c) Analysis of Why Test Fails

The inner jaxpr expects 4 inputs:
- `f:i32[]` - first shape dimension (should be `b` from outer)
- `g:i32[]` - second shape dimension (should be `a` from outer)
- `h:f32[f,g]` - first array argument
- `i:f32[f]` - second array argument

The agent only passes the last two (the arrays), missing the shape variables.

### d) Comparison with Gold Standard Solution

This test requires extracting MULTIPLE shape variables from the shapes of arrays:
- From `c:f32[b,a]` - need to extract both `b` and `a`
- From `d:f32[b]` - need to extract `b` (but not duplicate it)

The gold standard's `_extract_implicit_args` handles this by:
1. Iterating through the `in_type` to find implicit positions
2. For each explicit arg (array), extracting shape tracers from its shape
3. Matching DBIdx indices to place extracted shapes in the right positions
4. Using `core.same_referent` to handle shared dimensions

### e) How to Fix

The shape extraction logic needs to:
1. Handle multiple shape dimensions per array
2. Place them in the correct order in the argument list
3. Handle arrays that share shape dimensions (like both having `b`)
4. Match the inner jaxpr's expected argument signature

This requires implementing something equivalent to `_extract_implicit_args` from the gold standard.

### f) Requirement Clarity

The issue description shows a similar example at lines 66-74:
```python
def f(n):
    m = 2 * n
    x = lax.broadcast(jnp.float32(0.), (m, n))
    ...
```

It's fairly clear that multiple shape variables should work, but could emphasize:
- Arrays can have multiple dynamic dimensions
- Each distinct shape variable must be passed once
- Order matters - shape variables come before array arguments

---

## Failing Test #7: test_closing_over_and_broadcasting_polymorphic_shape

**Location:** tests/dynamic_api_test_oracle.py:337

### a) Expected Output

When a nested jit closes over a dynamic array and creates another array with the same shape:

```
{ lambda ; a:i32[]. let
    b:f32[a] = broadcast_in_dim[...] 0.0 a
    c:f32[a] = pjit[
      jaxpr={ lambda ; d:i32[] e:f32[d]. let
          f:f32[d] = broadcast_in_dim[...] 0.0 d
          g:f32[d] = add f e
        in (g,) }
      name=g
    ] a b      # <-- Should pass shape var a and array b
  in (c,) }
```

### b) Actual Output

The test fails with:
```
ValueError: Incompatible shapes for broadcasting: shapes=[(Traced<...>,), (Traced<...>,)]
```

This is a different error from the others. The issue occurs during the inner trace when trying to add two arrays.

### c) Analysis of Why Test Fails

This failure is more subtle. Inside the nested jit:
```python
def g():
    return jnp.zeros(n) + x
```

Both arrays should have shape `(n,)`, but the tracing system is seeing them as having incompatible shapes with different tracer objects.

The root cause is that:
1. `x` is closed over from the outer context - its shape has shape variable `a` from outer trace
2. `jnp.zeros(n)` creates a new array - its shape has shape variable `d` from inner trace
3. These are different tracer objects, so broadcasting thinks they're incompatible

This is actually a problem with how the agent handles lifted constants with tracers in their shapes (mentioned in agent_diff.patch lines 274-279), but the fix there may not be working correctly.

### d) Comparison with Gold Standard Solution

The gold standard solution:
1. In `new_const` (partial_eval.py line 507), calls `self._lift_tracers_in_aval(aval)`
2. This ensures that when a const with tracers in its shape is lifted, those tracers are properly associated with the current trace level
3. The `_lift_tracers_in_aval` method is supposed to handle this (it should exist in the codebase)

The agent added a similar line (agent_diff.patch lines 276-278):
```python
aval = self._lift_tracers_in_aval(aval)
```

But this relies on `_lift_tracers_in_aval` existing and working correctly, which may not be the case.

### e) How to Fix

The fix requires ensuring that when constants with dynamic shapes are lifted into an inner trace:
1. The shape tracers from the outer context are properly converted
2. They become tracers in the inner context that reference back to the outer values
3. Broadcasting can recognize that `n` from closure and `n` as input refer to the same dimension

This is a complex issue involving the interaction between closure handling and dynamic shapes. The gold standard solution handles this through proper tracer lifting in `new_const`.

Additionally, the staging rule needs to properly handle the case where the inner jaxpr closes over dynamic arrays, ensuring shape variables are passed correctly.

### f) Requirement Clarity

The issue description specifically mentions this scenario at lines 42-64:
> This is a tricky part. When `jax.jit` appears inside a function being traced with `make_jaxpr`, it has to handle dynamic shapes.

It provides examples of closing over dynamic-shaped arrays. However, it could be clearer about:
- How shape tracers from outer context should be lifted into inner traces
- The role of `_lift_tracers_in_aval`
- How the system should recognize that the same shape variable appears in multiple places

---

## Summary of Key Failure Patterns

### Pattern 1: Missing Shape Variables in Staged pjit (Tests 1, 2, 3, 4, 5, 6)

**Root Cause:** The agent's `pjit_staging_rule` doesn't properly extract and pass shape variables when creating pjit equations.

**Gold Standard Approach:**
- Adds `elif config.jax_dynamic_shapes:` branch in staging rule
- Uses `_out_type()` to convert Var references to DBIdx
- Uses `_extract_implicit_args()` to extract shape tracers from array shapes
- Ensures all implicit (shape) and explicit (array) args are passed to pjit

**Key Missing Implementation:**
The agent needs to implement:
1. `_extract_implicit_args` function (or equivalent)
2. Proper handling in the staging rule to include shape variables
3. Logic to extract shape tracers from the shapes of arrays being passed

### Pattern 2: Tracer Lifting Issues (Test 7)

**Root Cause:** When constants with tracers in their shapes are lifted into inner traces, the shape tracers aren't properly handled.

**Gold Standard Approach:**
- Calls `_lift_tracers_in_aval` in `new_const`
- This ensures shape tracers from outer context are properly represented in inner context

**Key Missing Implementation:**
The agent added the `_lift_tracers_in_aval` call but may be missing:
1. The implementation of `_lift_tracers_in_aval` itself
2. Proper handling of the lifted tracers to maintain shape relationships
3. Ensuring broadcast_shapes can recognize equivalent shape tracers

### Fundamental Architecture Difference

The gold standard solution uses a systematic approach with:
- **InputType/in_type**: Describes which args are implicit (shapes) vs explicit (arrays)
- **DBIdx**: De Bruijn indices for referencing inputs in types
- **InDBIdx/OutDBIdx**: References to input args vs output values
- **_extract_implicit_args**: Converts from user calling convention to jaxpr calling convention

The agent's solution tries to handle this more ad-hoc:
- Detects tracers in shapes on the fly
- Extracts them as needed
- Doesn't have a systematic way to thread them through staging

This ad-hoc approach works for simple cases but breaks down when:
- Jits with abstracted_axes are nested
- Multiple shape variables are involved
- Closures capture dynamic-shaped arrays

### Recommendations for Clearer Requirements

While the issue description is quite detailed, it could be improved by:

1. **Explicit Call Convention**: State clearly that at the jaxpr level, shape variables are explicit arguments (come first), but at the Python level, they're implicit (derived from array shapes).

2. **Staging Examples**: Provide more explicit examples showing the expected jaxpr structure when staging jit with abstracted_axes, especially for nested cases.

3. **Type System**: Explain the role of DBIdx, InDBIdx, OutDBIdx in the type system and how they're used in staging.

4. **Tracer Lifting**: Explicitly describe what should happen when a constant with tracers in its shape is lifted into an inner trace.

5. **Implementation Hints**: Mention that functions like `_extract_implicit_args` and `_out_type` are needed, and describe their responsibilities.

6. **Test-Driven**: Include the test cases (or similar ones) in the issue description to make the requirements concrete.

However, given that the PR successfully implements this, the issue description was sufficient for someone with deep understanding of the JAX internals. The challenge is that this is a complex interaction between multiple subsystems (tracing, staging, type system, dynamic shapes), and understanding one part doesn't necessarily make the others clear.