# Test Failure Analysis: Dynamic Shapes Support for JAX

## Overview
The AI agent attempted to implement dynamic shapes support for `jax.jit` with `abstracted_axes`, but the solution has a critical flaw that causes 16 out of 17 dynamic shape tests to fail. The primary issue is that shape variables (DynamicJaxprTracers) in DShapedArray objects are not being properly lifted/converted when creating constants during tracing, leading to unhashable type errors.

## Summary of Test Results
- **Total Tests**: 17 dynamic shape tests
- **Passed**: 1 test (test_basic_broadcast)
- **Failed**: 16 tests
- **Failure Pattern**: Most tests fail with "TypeError: unhashable type: 'DynamicJaxprTracer'"
- **Secondary Failure**: 1 test fails with "KeyError" due to unmapped tracer references

---

## Detailed Analysis by Failing Test

### Test 1: test_basic_add

**Expected Output:**
The test expects to create a jaxpr for a simple addition function `f(x, y) = x + y` with abstracted axes. The jaxpr should have:
- 3 input avals (1 shape variable + 2 arrays)
- 1 equation (the add operation)
- 1 output aval with the shape variable preserved

**Actual Output:**
```
TypeError: unhashable type: 'DynamicJaxprTracer'
  File "jax/_src/core.py", line 1680, in __hash__
    return hash((self.shape, self.dtype, self.weak_type))
```

**Why the Test Fails:**
When tracing the addition operation `x + y`, JAX needs to create a jaxpr for the nested jit call that happens internally. During this process:

1. The addition operation triggers a call to `_python_pjit_helper`
2. This calls `_pjit_jaxpr` which eventually calls `_create_pjit_jaxpr`
3. `_create_pjit_jaxpr` is decorated with `@lu.cache`, which requires hashing the function arguments
4. One of the arguments is the `in_type` which contains DShapedArray objects
5. These DShapedArray objects have shapes containing DynamicJaxprTracer objects
6. When Python tries to hash the DShapedArray (for caching), it calls `__hash__()` which tries to hash the shape tuple
7. Since DynamicJaxprTracers are not hashable, this fails

**Comparison with PR Solution:**
The PR solution addresses this by adding a call to `self._lift_tracers_in_aval(aval)` in the `new_const` method of DynamicJaxprTrace (line 507 in pr_diff.patch). This method:
- Checks if the aval is a DShapedArray with Tracer objects in its shape
- Calls `self.full_raise(d)` on each tracer in the shape, which converts outer-level tracers to the current trace level
- Returns an updated aval with the lifted tracers

The agent's solution is missing this critical step entirely.

**How to Fix:**
Add the `_lift_tracers_in_aval` call in the appropriate place. In the PR, it's added in `jax/interpreters/partial_eval.py` in the `new_const` method at line 1707 (after line 1706 where aval is computed):

```python
aval = self._lift_tracers_in_aval(aval)
```

**Was this clear from the issue?:**
The issue description doesn't explicitly mention this technical detail about lifting tracers in avals. However, it does mention that "shape variables should show up as implicit scalar integer inputs" and that operations need to work during tracing. The need to handle tracers properly during nested tracing contexts is an implementation detail that would require deep knowledge of JAX's tracing system. The issue could be clearer by mentioning: "When shape variables are tracers from an outer context, they need to be properly lifted when referenced in inner tracing contexts."

---

### Test 2: test_basic_batchpoly_neuralnet

**Expected Output:**
Tests tracing a neural network with batch polymorphism. Should create a jaxpr with:
- 9 input avals (1 shape variable for batch size + various params)
- Multiple equations for the neural network forward pass
- Shape variable preserved through the computation

**Actual Output:**
```
TypeError: unhashable type: 'DynamicJaxprTracer'
```
(Same error location as test_basic_add)

**Why the Test Fails:**
Identical root cause to test_basic_add. The neural network involves multiple operations (dot products, additions, tanh), all of which trigger the same caching/hashing issue.

**Comparison with PR Solution:**
Same fix needed - missing `_lift_tracers_in_aval` call.

**How to Fix:**
Same as test_basic_add.

**Was this clear from the issue?:**
No, same implementation detail issue as test_basic_add.

---

### Test 3: test_basic_dot

**Expected Output:**
Tests matrix-vector dot product with dynamic shapes. Should create a jaxpr with:
- 4 input avals (2 shape variables + 1 matrix + 1 vector)
- 1 dot_general equation
- Output vector shape referencing the correct shape variable

**Actual Output:**
```
TypeError: unhashable type: 'DynamicJaxprTracer'
```

**Why the Test Fails:**
Same root cause - the dot operation triggers internal jit compilation which hits the unhashable tracer issue.

**Comparison with PR Solution:**
Same fix needed.

**How to Fix:**
Same as test_basic_add.

**Was this clear from the issue?:**
No.

---

### Test 4: test_basic_jnp

**Expected Output:**
Tests basic jnp operations (sin, add, sum) with dynamic shapes. Should create jaxpr with 3 equations.

**Actual Output:**
```
TypeError: unhashable type: 'DynamicJaxprTracer'
```

**Why the Test Fails:**
Same root cause.

**Comparison with PR Solution:**
Same fix needed.

**How to Fix:**
Same as test_basic_add.

**Was this clear from the issue?:**
No.

---

### Test 5: test_closing_over_and_broadcasting_polymorphic_shape

**Expected Output:**
Tests nested jit with closures over dynamically-shaped arrays. The inner jit should:
- Close over array `x` with dynamic shape
- Create a new array with the same dynamic shape
- Add them together
- The outer jaxpr should show a pjit equation with correct shape variable flow

**Actual Output:**
```
TypeError: unhashable type: 'DynamicJaxprTracer'
```

**Why the Test Fails:**
Same root cause - when the nested jit creates its jaxpr, it hits the hashing issue.

**Comparison with PR Solution:**
Same fix needed.

**How to Fix:**
Same as test_basic_add.

**Was this clear from the issue?:**
The issue describes nested jit scenarios extensively (lines 40-77), but doesn't explicitly mention the tracer lifting requirement.

---

### Test 6: test_closing_over_dynamic_shape

**Expected Output:**
Tests nested jit closing over dynamically-shaped array. Should show:
- Computation of `m = 2 * n`
- Creation of array with shape `m`
- Nested jit that returns the array
- Shape variable `m` (a computed value) flows through correctly

**Actual Output:**
```
TypeError: unhashable type: 'DynamicJaxprTracer'
```

**Why the Test Fails:**
Same root cause.

**Comparison with PR Solution:**
Same fix needed.

**How to Fix:**
Same as test_basic_add.

**Was this clear from the issue?:**
Issue mentions computed shapes (line 57), but not the implementation detail.

---

### Test 7: test_closing_over_polymorphic_shape

**Expected Output:**
Tests simplest nested jit case - closing over a dynamically-shaped array:
```python
def f(n):
    x = jnp.zeros(n)
    return jax.jit(lambda: x)()
```
Should create a jaxpr with a pjit equation that takes the shape variable and array as inputs.

**Actual Output:**
```
KeyError: 139320548666528
  File "jax/interpreters/partial_eval.py", line 1610, in newvar
    new_shape = [self.frame.tracer_to_var[id(d)] if isinstance(d, Tracer) else d
                 ^^^^^^^^^^^^^^^^^^^^^^^^^
                 for d in aval.shape]
```

**Why the Test Fails:**
This test hits a different (but related) issue. When the nested jit closes over `x`, which has a dynamic shape containing a tracer from the outer context:

1. The inner jit's tracing needs to create a constant for the closed-over `x`
2. This calls `full_raise` on the value
3. Eventually it calls `newvar` to create a Var for the tracer
4. `newvar` tries to create a shape by looking up each dimension tracer in `self.frame.tracer_to_var`
5. However, the dimension tracer is from an *outer* trace level and hasn't been registered in the inner frame's `tracer_to_var` mapping
6. This causes a KeyError

The root cause is still the missing `_lift_tracers_in_aval` call. If tracers in the shape were properly lifted to the current trace level before creating the constant, they would be in the `tracer_to_var` mapping.

**Comparison with PR Solution:**
The PR's `_lift_tracers_in_aval` method calls `self.full_raise(d)` on each tracer in the shape. This ensures that outer-level tracers are converted to the current trace level, which registers them properly.

**How to Fix:**
Same as test_basic_add - add the `_lift_tracers_in_aval` call.

**Was this clear from the issue?:**
The issue explicitly mentions nested jit scenarios (lines 40-77) and states "shape variables from outer context need to be accessible when nested jit closes over dynamically-shaped arrays" (line 77). However, it doesn't explain the implementation mechanism.

---

### Test 8: test_closing_over_polymorphic_shape_and_adding

**Expected Output:**
Similar to test 7 but with addition inside the closure:
```python
@jax.jit
def g():
    return x + y  # both dynamically shaped
```

**Actual Output:**
```
TypeError: unhashable type: 'DynamicJaxprTracer'
```

**Why the Test Fails:**
Combined effect of test 7's issue (closing over arrays) and test 1's issue (performing operations that trigger hashing).

**Comparison with PR Solution:**
Same fix needed.

**How to Fix:**
Same as test_basic_add.

**Was this clear from the issue?:**
Issue mentions this scenario (lines 56-65) but not the implementation detail.

---

### Test 9: test_closing_over_repeated_shapes

**Expected Output:**
Tests closing over array with repeated shape variables (e.g., shape `(m, m)`). Should preserve shape variable identity.

**Actual Output:**
```
TypeError: unhashable type: 'DynamicJaxprTracer'
```

**Why the Test Fails:**
Same root cause.

**Comparison with PR Solution:**
Same fix needed.

**How to Fix:**
Same as test_basic_add.

**Was this clear from the issue?:**
Issue mentions repeated shapes (test expects shape variables to maintain identity) but not the implementation detail.

---

### Test 10: test_jit_abstracted_axes_staging

**Expected Output:**
Tests staging (make_jaxpr) of a jit function with abstracted_axes:
```python
@partial(jax.jit, abstracted_axes=('n',))
def f(x):
    return jnp.sum(x)
jaxpr = jax.make_jaxpr(f)(jnp.ones(3))
```
Should create a jaxpr with a pjit equation that receives both the concrete size (3) and the array as inputs.

**Actual Output:**
```
TypeError: unhashable type: 'DynamicJaxprTracer'
```

**Why the Test Fails:**
This test specifically exercises the staged execution path that the agent added (`_python_pjit_staged`). The agent's implementation of staging creates tracers for shape variables but doesn't handle them properly when they flow through nested operations.

**Comparison with PR Solution:**
The PR doesn't add a separate `_python_pjit_staged` function. Instead, it handles dynamic shapes uniformly in the `common_infer_params` path by:
1. Using `pe.infer_lambda_input_type` to determine the input type with shape variables
2. Using `_extract_implicit_args` to extract the actual tracer/value for each implicit shape variable
3. Prepending these implicit args to the argument list

The agent's approach of having a separate staging path adds complexity and doesn't integrate well with the existing infrastructure.

**How to Fix:**
The agent's architecture is fundamentally different from the PR's. To fix this specific test:
1. Add `_lift_tracers_in_aval` call (same as other tests)
2. Or, refactor to follow the PR's architecture which avoids the need for special staging handling

**Was this clear from the issue?:**
The issue explicitly describes this scenario (lines 86-104): "When a jit with `abstracted_axes` gets staged through `make_jaxpr`". However, it describes the expected behavior, not the implementation approach.

---

### Test 11: test_jit_abstracted_axes_staging2

**Expected Output:**
More complex staging scenario where the jitted function is called with a computed shape:
```python
jaxpr = jax.make_jaxpr(lambda n: fun(jnp.ones(n + n)))(3)
```

**Actual Output:**
```
TypeError: unhashable type: 'DynamicJaxprTracer'
```

**Why the Test Fails:**
Same as test 10 - the staging path doesn't handle tracers properly.

**Comparison with PR Solution:**
The PR's unified approach handles this naturally.

**How to Fix:**
Same as test 10.

**Was this clear from the issue?:**
Yes, this is described in the staging section of the issue.

---

### Test 12: test_jit_abstracted_axes_staging3

**Expected Output:**
Tests when both outer make_jaxpr and inner jit have abstracted_axes:
```python
f = jax.jit(jnp.sum, abstracted_axes=('n',))
jaxpr = jax.make_jaxpr(f, abstracted_axes=('n',))(jnp.arange(3.))
```

**Actual Output:**
```
TypeError: unhashable type: 'DynamicJaxprTracer'
```

**Why the Test Fails:**
Same as test 10.

**Comparison with PR Solution:**
The PR handles this case in the unified path.

**How to Fix:**
Same as test 10.

**Was this clear from the issue?:**
Yes, explicitly mentioned (lines 98-99).

---

### Test 13: test_passing_in_equal_polymorphic_shapes_and_adding

**Expected Output:**
Tests passing the same dynamically-shaped array twice to a nested jit:
```python
return g(x, x)  # where g adds them
```
Should recognize that both arguments have the same shape variable.

**Actual Output:**
```
TypeError: unhashable type: 'DynamicJaxprTracer'
```

**Why the Test Fails:**
Same root cause as other tests.

**Comparison with PR Solution:**
Same fix needed.

**How to Fix:**
Same as test_basic_add.

**Was this clear from the issue?:**
Yes, the issue mentions that "shared names mean matching dimensions" (line 28).

---

### Test 14: test_shape_errors_distinct_vars

**Expected Output:**
Should raise an error about incompatible shapes when trying to add arrays with different shape variables:
```python
abstracted_axes=({0: 'n'}, {0: 'm'})
```

**Actual Output:**
```
TypeError: unhashable type: 'DynamicJaxprTracer'
AssertionError: "[Ii]ncompatible shapes for broadcasting" does not match "unhashable type: 'DynamicJaxprTracer'"
```

**Why the Test Fails:**
The test expects a shape error to be raised, but instead hits the unhashable tracer error first. The shape checking code would normally detect the incompatibility, but it never runs because the code crashes earlier due to the hashing issue.

**Comparison with PR Solution:**
With the fix, the shape checking logic would run and properly detect the incompatible shapes, raising the expected error.

**How to Fix:**
Same as test_basic_add. Once tracers are properly handled, the shape checking will work.

**Was this clear from the issue?:**
Yes, the issue explicitly states "Incompatible shapes should raise errors" with specific examples (lines 34-37).

---

### Test 15: test_shape_errors_var_and_lit

**Expected Output:**
Should raise an error when trying to add an array with a shape variable to an array with a literal shape:
```python
abstracted_axes=({0: 'n'}, {})  # first has var, second is literal
```

**Actual Output:**
```
TypeError: unhashable type: 'DynamicJaxprTracer'
AssertionError: "[Ii]ncompatible shapes for broadcasting" does not match "unhashable type: 'DynamicJaxprTracer'"
```

**Why the Test Fails:**
Same as test 14 - the shape error checking never runs because of the earlier crash.

**Comparison with PR Solution:**
Same as test 14.

**How to Fix:**
Same as test_basic_add.

**Was this clear from the issue?:**
Yes, explicitly mentioned (lines 34-37).

---

### Test 16: test_staging_repeated_nested

**Expected Output:**
Complex nested scenario with multiple computed shapes and passing arrays to nested jit:
```python
m = 2 * n
x = zeros((m, n))
y = zeros(m)
return jax.jit(lambda x, y: x.sum(1) + y)(x, y)
```

**Actual Output:**
```
TypeError: unhashable type: 'DynamicJaxprTracer'
```

**Why the Test Fails:**
Same root cause - multiple dynamic shape operations all hit the hashing issue.

**Comparison with PR Solution:**
Same fix needed.

**How to Fix:**
Same as test_basic_add.

**Was this clear from the issue?:**
Yes, explicitly described (lines 68-74).

---

## Key Failure Patterns

### Pattern 1: Unhashable Tracer Error (15 tests)
**Root Cause**: Missing `_lift_tracers_in_aval` call in `DynamicJaxprTrace.new_const` method.

**Mechanism**:
1. When dynamic shapes are used, DShapedArray objects contain Tracer objects in their shape tuple
2. These avals are passed to cached functions (like `_create_pjit_jaxpr`)
3. Python's `@lru_cache` tries to hash the arguments
4. DShapedArray.__hash__() tries to hash the shape tuple
5. Tracers are not hashable → TypeError

**Fix**: Add one line in `jax/interpreters/partial_eval.py` at line ~1707:
```python
aval = self._lift_tracers_in_aval(aval)
```

This ensures that tracers from outer contexts are properly raised to the current trace level before being stored in avals.

### Pattern 2: KeyError for Unmapped Tracer (1 test)
**Root Cause**: Same underlying issue - tracers not lifted to current trace level.

**Mechanism**:
1. Nested jit closes over dynamically-shaped array
2. Shape contains tracer from outer context
3. Inner trace tries to create Var for shape dimension
4. Looks up tracer in `frame.tracer_to_var` mapping
5. Tracer is from outer level and not in mapping → KeyError

**Fix**: Same as Pattern 1 - lifting tracers properly registers them.

### Pattern 3: Architectural Differences
The agent's solution introduces a separate `_python_pjit_staged` function to handle the case when a jitted function with abstracted_axes is called inside a tracing context. This adds significant complexity:

- **Agent's approach**: Check if args contain tracers, and if so, call `_python_pjit_staged` which:
  - Creates a jaxpr with dynamic shapes
  - Extracts implicit shape inputs
  - Emits a pjit primitive binding

- **PR's approach**: Handle dynamic shapes uniformly in `common_infer_params`:
  - Always check for `abstracted_axes`
  - If present, use `pe.infer_lambda_input_type` to get the full input type
  - Extract implicit args using `_extract_implicit_args`
  - Pass everything through the standard compilation path

The PR's approach is simpler and more maintainable because it doesn't require special-casing traced vs. non-traced execution.

---

## Comparison: Agent vs. PR Solutions

### What the Agent Got Right:
1. Removed the ValueError that blocked dynamic shapes with pjit (line 184 in agent patch)
2. Added abstracted_axes parameter to PjitInfo tuple
3. Added `_flat_axes_specs` helper function
4. Attempted to handle implicit shape variables
5. Recognized need for special handling during staging

### What the Agent Got Wrong:
1. **Critical**: Missing `_lift_tracers_in_aval` call - this single line would fix 15/16 test failures
2. Overly complex architecture with separate staging path
3. The `_extract_implicit_sizes` function has logic issues
4. The `_python_pjit_staged` function doesn't integrate well with existing trace infrastructure
5. Missing proper handling in `pjit_staging_rule` for shape variable remapping

### Key Differences in Architecture:

| Aspect | Agent Solution | PR Solution |
|--------|---------------|-------------|
| Staging detection | Check if args contain tracers | No special detection needed |
| Implicit arg extraction | Custom `_extract_implicit_sizes` | Reuses `_extract_implicit_args` from same module |
| Code path | Separate `_python_pjit_staged` vs normal | Unified path with conditional logic |
| Integration | Adds new functions | Modifies existing functions |
| Complexity | Higher (more code paths) | Lower (unified handling) |

---

## Root Cause Analysis

The fundamental issue is that **JAX's tracing system requires careful management of tracer objects across trace levels**. When shape variables (which are tracers) appear in AbstractValues:

1. They must be at the correct trace level for the current context
2. They must be registered in the trace's `tracer_to_var` mapping
3. They must be hashable (which requires conversion to appropriate form)

The PR solves this with a simple, elegant fix: `_lift_tracers_in_aval`. This method:
- Detects tracers in aval shapes
- Calls `full_raise` to lift them to the current trace level
- Returns an updated aval with properly lifted tracers

The agent missed this entirely, leading to cascade failures throughout the dynamic shapes system.

---

## Recommendations for Clearer Issue Description

While the issue provides extensive examples of expected behavior, it could be improved by:

1. **Mentioning tracer management**: "When shape variables are tracers from an outer tracing context, they need to be lifted to the current trace level before being stored in AbstractValues."

2. **Describing the implementation approach**: "Shape variables should be handled uniformly in the compilation path by using `infer_lambda_input_type` to determine implicit inputs and `_extract_implicit_args` to extract their values."

3. **Clarifying error handling**: "Shape incompatibility errors should be raised during shape checking, not during hash computation."

4. **Providing implementation hints**: "Consider how existing dynamic shape support in `partial_eval.py` handles tracers in shapes, particularly the `_lift_tracers_in_aval` method."

However, the issue does provide excellent test cases that cover all the important scenarios, which helped identify that all failures stem from the same root cause.

---

## Conclusion

The agent's solution demonstrates understanding of the high-level requirements but fails to implement a critical low-level detail: properly lifting tracers in abstract values. This single missing line of code (`aval = self._lift_tracers_in_aval(aval)`) is responsible for 15 of the 16 test failures. The remaining failure is a different manifestation of the same root cause.

Additionally, the agent's architectural approach is more complex than necessary, introducing a separate code path for staged execution that the PR's solution avoids through unified handling of dynamic shapes.

The fix is straightforward: add the missing line and optionally refactor to follow the PR's simpler architecture. The issue description could have been clearer about the tracer management requirements, but the provided test cases are excellent for validating the implementation.