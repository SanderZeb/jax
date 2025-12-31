# Test Failure Analysis for JAX Dynamic Shapes Support

This analysis examines why 16 tests failed after applying the AI agent's solution for enabling dynamic shapes support with jax.jit.

## Overview of Key Issues

The agent solution has THREE critical missing components compared to the gold standard (PR) solution:

1. **Missing `_lift_tracers_in_aval` call in partial_eval.py**: The gold solution adds a crucial line in the `new_const` method that lifts tracers within avals, which is essential for nested jit scenarios.

2. **Incorrect implicit argument extraction**: The agent solution extracts implicit args from concrete array shapes (`args_flat[explicit_idx].shape[dim_idx]`) instead of from tracer avals (`arg.aval.shape`), making it incompatible with nested jit where arguments are tracers.

3. **Caching issues with @lu.cache**: While both solutions use `@lu.cache`, the agent solution doesn't properly handle the case where avals contain tracers, leading to unhashable type errors.

---

## Detailed Analysis by Test

### Test 1: test_basic_add

**a) Expected Output:**
The test expects to create a jaxpr for `x + y` with abstracted_axes, where:
- jaxpr should have 3 in_avals: one shape variable (i32[]) and two arrays (i32[a], i32[a])
- jaxpr should have 1 equation (the add operation)
- Output shape should reference the same shape variable

**b) Actual Output:**
```
TypeError: unhashable type: 'DynamicJaxprTracer'
  File "jax/_src/core.py", line 1680, in __hash__
    return hash((self.shape, self.dtype, self.weak_type))
```

**c) Analysis of why the test fails:**
The test fails when trying to hash an aval in `_create_pjit_jaxpr` which is decorated with `@lu.cache`. The aval contains a `DynamicJaxprTracer` in its shape tuple (from the abstracted axis), which cannot be hashed. This happens because:

1. `jax.make_jaxpr` traces the function with dynamic shapes
2. This creates DShapedArrays with Tracer objects in the shape dimensions
3. When the addition `x + y` is executed, it calls through to `jax.jit` (which uses pjit internally)
4. The pjit code tries to call `_create_pjit_jaxpr` with these avals
5. The `@lu.cache` decorator tries to hash the arguments to check the cache
6. Hashing fails because tracers are unhashable

**d) Comparison with gold standard solution:**
The gold standard solution works because:
- It uses tracers correctly via `_extract_implicit_args` which works with `arg.aval.shape` (tracer avals)
- It has the `_lift_tracers_in_aval` call in partial_eval.py that properly handles tracers in nested contexts
- The staging rule properly resolves tracer references without trying to hash them

The agent solution fails because:
- It tries to extract implicit args from concrete shapes during pjit parameter inference
- It doesn't have the `_lift_tracers_in_aval` fix
- The avals passed to cached functions still contain raw tracers

**e) How the test could be fixed:**
To fix this test in the agent solution:
1. Add the `_lift_tracers_in_aval` call in `new_const` method of DynamicJaxprTrace
2. Modify `_extract_implicit_args` equivalent logic to work with tracer avals instead of concrete shapes
3. Ensure that when pjit is called during tracing, the shape tracers are properly handled

**f) Was this requirement clear from the issue description?**
The issue description mentions: "Standard ops like `x + y`, `jnp.dot(x, y)`, `jnp.sin(x)` need to work when arrays have dynamic shapes."

This requirement IS clear, but the implementation complexity of handling tracers during nested tracing is a subtle detail that requires deep JAX internals knowledge. The issue doesn't explicitly state "you must handle tracer objects in shape dimensions when operations trigger nested jit calls," but this is implied by the requirement that basic operations must work.

The issue could be clearer by adding: "Note: When operations like `x + y` are executed during make_jaxpr tracing, they may trigger nested jit compilation where shape dimensions are Tracer objects. The implementation must handle this case without trying to hash or concretize tracers."

---

### Test 2: test_basic_batchpoly_neuralnet

**a) Expected Output:**
Creates a jaxpr for a neural network loss function with batch size abstracted. Should produce a jaxpr with proper shape variable handling through the network layers.

**b) Actual Output:**
```
TypeError: unhashable type: 'DynamicJaxprTracer'
```
Same stack trace as test_basic_add.

**c) Analysis:**
Same root cause as test_basic_add. The neural network operations (matmul, etc.) internally use jit/pjit, and when traced with dynamic shapes, the shape dimensions contain tracers that cannot be hashed by the caching decorator.

**d) Comparison with gold standard:**
Same differences as test_basic_add. The gold solution handles tracers properly at all levels.

**e) How to fix:**
Same fixes as test_basic_add.

**f) Requirement clarity:**
The issue says operations "need to work" but doesn't explicitly mention neural networks. However, the requirement that "Standard ops like `x + y`, `jnp.dot(x, y)` need to work" implies that more complex compositions should also work. This is a reasonable expectation.

---

### Test 3: test_basic_dot

**a) Expected Output:**
Jaxpr for dot product with abstracted axes on both matrix and vector, producing proper shape variable relationships in the output.

**b) Actual Output:**
```
TypeError: unhashable type: 'DynamicJaxprTracer'
```

**c) Analysis:**
Same as test_basic_add. The dot operation triggers internal jit with unhashable tracer shapes.

**d-f):** Same as test_basic_add.

---

### Test 4: test_basic_jnp

**a) Expected Output:**
Jaxpr with 2 in_avals, 3 equations (sin, add, reduce_sum), and scalar output.

**b) Actual Output:**
```
TypeError: unhashable type: 'DynamicJaxprTracer'
```

**c) Analysis:**
Same root cause. Operations like `jnp.sin` and `+` use jit internally.

**d-f):** Same as test_basic_add.

---

### Test 5: test_closing_over_and_broadcasting_polymorphic_shape

**a) Expected Output:**
Test expects nested jit to work when closing over an array with polymorphic shape and then broadcasting with it. The jaxpr should show a pjit equation receiving the shape variable and array.

**b) Actual Output:**
```
TypeError: unhashable type: 'DynamicJaxprTracer'
```

**c) Analysis:**
When the inner `jax.jit(lambda m: lax.broadcast(...))` is traced, it tries to create a pjit with shape variables from the outer trace context. The caching fails on unhashable tracers.

**d-f):** Same as test_basic_add, but even more critically demonstrates the need for proper tracer handling in nested contexts.

---

### Test 6: test_closing_over_dynamic_shape

**a) Expected Output:**
```python
def f(n):
    m = 2 * n
    x = jnp.zeros(m)
    return jax.jit(lambda: x)()
```
Should produce a jaxpr where the inner pjit receives both the computed shape variable `m` and the array, with proper shape references maintained.

**b) Actual Output:**
```
KeyError: 139491214587792
```
In `jax/interpreters/partial_eval.py:1610` in the `newvar` method, when trying to look up a tracer id in `self.tracer_to_var`.

**c) Analysis:**
This is a different error from the unhashable tracer issue! The KeyError indicates that when creating a new variable for a DShapedArray, the system tries to map shape dimensions (which are tracers) to variables, but the tracer ID is not found in the mapping.

This happens because:
1. The outer trace creates a variable `m = 2 * n`
2. An array `x` with shape `(m,)` is created, where `m` is a tracer from the outer context
3. The inner `jax.jit` is traced, which creates a new trace level
4. When the inner jit tries to create constants from the closed-over array `x`, it needs to create a variable for the aval
5. The aval has shape `(m,)` where `m` is a tracer from the OUTER context
6. But the inner trace frame doesn't have `m` in its `tracer_to_var` mapping because `m` belongs to a different trace level

The gold solution fixes this with the `_lift_tracers_in_aval` call, which properly handles tracers from outer contexts.

**d) Comparison with gold standard:**
The gold solution adds this critical line in `partial_eval.py`:
```python
aval = self._lift_tracers_in_aval(aval)
```
in the `new_const` method. This method (which already exists in the codebase) lifts tracers from the aval to the current trace level, ensuring that when we create variables for shapes, all referenced tracers are properly in the current frame's mapping.

The agent solution is missing this entirely.

**e) How to fix:**
Add the `_lift_tracers_in_aval` call in the `new_const` method of `DynamicJaxprTrace` class in `partial_eval.py`, exactly as shown in the gold solution.

**f) Requirement clarity:**
The issue clearly states: "Basically, shape variables from outer context need to be accessible when nested jit closes over dynamically-shaped arrays."

This requirement IS clear. However, the mechanism (that tracers need to be "lifted" to the current trace level) is an implementation detail that requires deep JAX knowledge. The issue could be clearer by stating: "Implementation note: When nested jit closes over arrays with shape dimensions that are tracers from an outer context, those tracers must be lifted to the inner trace level to maintain proper variable mappings."

---

### Test 7: test_closing_over_polymorphic_shape

**a) Expected Output:**
```python
def f(n):
    x = jnp.zeros(n)
    return jax.jit(lambda: x)()
```
Should create a jaxpr where the pjit equation receives the shape variable `n` and the array `x`, with output shape referencing the same `n`.

**b) Actual Output:**
```
KeyError: 139491213537856
```
Same as test 6.

**c) Analysis:**
Same root cause as test 6 - missing `_lift_tracers_in_aval` call causes tracer IDs from outer context to not be found in inner trace frame's mapping.

**d-f):** Same as test 6.

---

### Test 8: test_closing_over_polymorphic_shape_and_adding

**a) Expected Output:**
Nested jit should close over two arrays with polymorphic shapes and add them. The pjit should receive the shape variable and both arrays as inputs.

**b) Actual Output:**
```
TypeError: unhashable type: 'DynamicJaxprTracer'
```

**c) Analysis:**
This test hits the unhashable tracer error (unlike tests 6-7 which hit KeyError). The difference is that this test performs an addition inside the nested jit, which triggers another level of pjit compilation. When that compilation tries to cache with tracers in the avals, it fails.

**d-f):** Same as test_basic_add.

---

### Test 9: test_closing_over_repeated_shapes

**a) Expected Output:**
Tests closing over multiple arrays that share the same polymorphic shape variable.

**b) Actual Output:**
```
TypeError: unhashable type: 'DynamicJaxprTracer'
```

**c-f):** Same as test_basic_add.

---

### Test 10: test_jit_abstracted_axes_staging

**a) Expected Output:**
When a jit with abstracted_axes is itself staged through make_jaxpr, it should produce a jaxpr containing a pjit equation that properly receives shape variables and arrays.

**b) Actual Output:**
```
TypeError: unhashable type: 'DynamicJaxprTracer'
```

**c) Analysis:**
This is the "staging jit with abstracted_axes" scenario mentioned in the issue. When the inner jit (which has abstracted_axes) is staged, it tries to create a pjit with dynamic shapes, hitting the unhashable tracer issue.

**d) Comparison with gold standard:**
The gold solution properly implements the staging rule for pjit to handle shape variables. The agent solution has an attempt at this in `pjit_staging_rule`, but it still fails due to the caching issue earlier in the pipeline.

**e-f):** Same as test_basic_add, with additional note that the issue explicitly mentions this scenario.

---

### Test 11: test_jit_abstracted_axes_staging2

**a) Expected Output:**
Similar to test 10, but with computed shapes (n + n).

**b) Actual Output:**
```
TypeError: unhashable type: 'DynamicJaxprTracer'
```

**c-f):** Same as test 10.

---

### Test 12: test_jit_abstracted_axes_staging3

**a) Expected Output:**
Staging a jit with abstracted_axes through make_jaxpr that also has abstracted_axes.

**b) Actual Output:**
```
TypeError: unhashable type: 'DynamicJaxprTracer'
```

**c-f):** Same as test 10.

---

### Test 13: test_passing_in_equal_polymorphic_shapes_and_adding

**a) Expected Output:**
Passing the same polymorphic-shaped array twice to a nested jit, which adds them.

**b) Actual Output:**
```
TypeError: unhashable type: 'DynamicJaxprTracer'
```

**c-f):** Same as test_basic_add.

---

### Test 14: test_shape_errors_distinct_vars

**a) Expected Output:**
Should raise an exception with message matching "[Ii]ncompatible shapes for broadcasting" because arrays with different shape variables ('n' and 'm') are being added.

**b) Actual Output:**
```
AssertionError: "[Ii]ncompatible shapes for broadcasting" does not match "unhashable type: 'DynamicJaxprTracer'"
```

**c) Analysis:**
The test expects shape checking to detect incompatible shapes, but instead hits the unhashable tracer error before shape checking can occur. This is because the operation fails during tracing/compilation rather than during shape inference.

**d) Comparison with gold standard:**
The gold solution properly traces the operation and performs shape checking, raising the expected incompatibility error. The agent solution fails earlier.

**e) How to fix:**
Same fixes as test_basic_add. Once tracers can be properly handled, the shape checking logic will run and raise the expected error.

**f) Requirement clarity:**
The issue clearly states: "Incompatible shapes should raise errors: Variable vs literal mismatch... Different vars for same dim..."

This requirement is clear. The test is correctly written to verify this behavior.

---

### Test 15: test_shape_errors_var_and_lit

**a) Expected Output:**
Should raise an exception for incompatible shapes when one array has shape variable and another has literal dimension.

**b) Actual Output:**
```
AssertionError: "[Ii]ncompatible shapes for broadcasting" does not match "unhashable type: 'DynamicJaxprTracer'"
```

**c-f):** Same as test 14.

---

### Test 16: test_staging_repeated_nested

**a) Expected Output:**
Tests nested staging of jit calls with shape variables.

**b) Actual Output:**
```
TypeError: unhashable type: 'DynamicJaxprTracer'
```

**c-f):** Same as test_basic_add.

---

## Summary of Key Failure Patterns

### Pattern 1: Unhashable Tracer Errors (14 tests)
**Tests affected:** test_basic_add, test_basic_batchpoly_neuralnet, test_basic_dot, test_basic_jnp, test_closing_over_and_broadcasting_polymorphic_shape, test_closing_over_polymorphic_shape_and_adding, test_closing_over_repeated_shapes, test_jit_abstracted_axes_staging, test_jit_abstracted_axes_staging2, test_jit_abstracted_axes_staging3, test_passing_in_equal_polymorphic_shapes_and_adding, test_shape_errors_distinct_vars, test_shape_errors_var_and_lit, test_staging_repeated_nested

**Root cause:** The `@lu.cache` decorator on `_create_pjit_jaxpr` tries to hash avals that contain `DynamicJaxprTracer` objects in their shape dimensions, which are unhashable.

**Why gold solution works:** The gold solution's `_extract_implicit_args` function properly extracts tracers from `arg.aval.shape` (tracer avals) rather than concrete shapes. Combined with the `_lift_tracers_in_aval` fix, tracers are properly handled without attempting to hash them during caching.

**What's missing in agent solution:**
1. The agent extracts implicit args from concrete array shapes (`args_flat[explicit_idx].shape[dim_idx]`), which doesn't work when args are tracers
2. Missing `_lift_tracers_in_aval` call in partial_eval.py
3. The implementation doesn't account for the fact that during tracing, the arguments might themselves be tracers with dynamic shape dimensions

### Pattern 2: KeyError for Tracer IDs (2 tests)
**Tests affected:** test_closing_over_dynamic_shape, test_closing_over_polymorphic_shape

**Root cause:** When nested jit closes over arrays with shape dimensions that are tracers from an outer context, the inner trace frame tries to create variables for those shape tracers but can't find them in its `tracer_to_var` mapping.

**Why gold solution works:** The `_lift_tracers_in_aval` call in the `new_const` method lifts tracers from outer contexts to the current trace level, ensuring they're properly registered in the current frame's mapping.

**What's missing in agent solution:** The agent is completely missing the `_lift_tracers_in_aval` call in `partial_eval.py`.

### Pattern 3: Wrong Error Messages (2 tests)
**Tests affected:** test_shape_errors_distinct_vars, test_shape_errors_var_and_lit

**Root cause:** These tests expect shape incompatibility errors, but the agent solution fails earlier with unhashable tracer errors, so the shape checking logic never runs.

**Why gold solution works:** By fixing the tracer handling, the gold solution allows shape checking to run and produce the expected errors.

---

## Critical Missing Components in Agent Solution

### 1. Missing `_lift_tracers_in_aval` in partial_eval.py
**Location:** Should be in the `new_const` method of `DynamicJaxprTrace` class
**Impact:** Causes KeyError failures (tests 6-7) and contributes to overall tracer handling issues
**Fix:** Add one line: `aval = self._lift_tracers_in_aval(aval)` after getting the aval in `new_const`

### 2. Incorrect Implicit Argument Extraction
**Location:** `common_infer_params` function in pjit.py (lines 80-103 of agent patch)
**Current implementation:**
```python
implicit_args[dim.val] = args_flat[explicit_idx].shape[dim_idx]
```
**Should be:**
```python
args[d1.val] = d2  # where d2 comes from arg.aval.shape
```
**Impact:** Makes implicit arg extraction incompatible with tracers
**Fix:** Replace inline extraction with a proper `_extract_implicit_args` function that works with tracer avals

### 3. Improper Handling of Tracers in Cached Functions
**Location:** `_create_pjit_jaxpr` and related cached functions
**Issue:** While the agent has some checks for tracers (`_avals_have_tracers`), the overall architecture still tries to pass tracer-containing avals to cached functions
**Impact:** Causes unhashable tracer errors in 14 tests
**Fix:** Restructure to use `in_type` properly and ensure tracers are extracted/handled before caching attempts

---

## Recommendations for Improving the Issue Description

While the issue description is generally clear about what needs to work, it could be improved in these areas:

1. **Tracer Handling:** Add a note: "Implementation note: When operations are executed during make_jaxpr tracing, arguments and shape dimensions may be Tracer objects. The implementation must handle these without attempting to hash, concretize, or otherwise improperly use tracers."

2. **Nested Contexts:** Clarify: "When nested jit closes over arrays with polymorphic shapes, the shape tracers from the outer context must be properly lifted/registered in the inner trace frame's variable mappings."

3. **Implementation Details:** Add a section: "Key JAX internals to understand: DynamicJaxprTrace, _lift_tracers_in_aval, the difference between concrete values and tracers, and how @lu.cache interacts with tracers."

4. **Testing Strategy:** Suggest: "Test incrementally: first get basic operations working without nested jit, then add nested jit without operations, then nested jit with operations. This helps isolate tracer handling issues."

Overall, the issue description sets clear functional requirements but could better guide implementers on the tricky tracer handling aspects that require deep JAX internals knowledge.