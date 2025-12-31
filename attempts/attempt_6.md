# Test Failure Analysis for Dynamic Shapes Support in JAX

## Overview

The AI agent's solution attempted to enable dynamic shapes support with `jax.jit` and `abstracted_axes`, but failed to implement the complete infrastructure required. Three tests are failing, all related to the handling of `abstracted_axes` - a feature that allows shape variables to be abstracted and passed as implicit scalar arguments.

---

## Test 1: test_jit_abstracted_axes_staging

### Expected Output
The test expects a pjit equation with TWO invars:
```python
e.invars = [Literal(3), a]  # Shape variable literal AND the array
```

The expected jaxpr structure is:
```
{ lambda ; a:f32[3]. let
    b:f32[] = pjit[
      jaxpr={ lambda ; c:i32[] d:f32[c]. let
          e:f32[] = reduce_sum[axes=(0,)] d
        in (e,) }
      name=f
    ] 3 a         # <-- TWO inputs: the literal 3 and array a
  in (b,) }
```

### Actual Output
The agent's solution only produces ONE invar:
```python
e.invars = [a]  # Only the array, missing the shape variable
```

### Analysis of Why the Test Fails

The root cause is that the agent's solution is **missing the entire abstracted_axes handling infrastructure**. Specifically:

1. **Missing `_flat_axes_specs` function**: This function should process the `abstracted_axes` parameter and create axis specifications that determine which dimensions should be abstracted.

2. **Missing `pe.infer_lambda_input_type` call**: The gold standard calls `pe.infer_lambda_input_type(axes_specs, explicit_args)` in `common_infer_params` to compute the full input type including both:
   - Implicit arguments (shape variables like `c:i32[]`)
   - Explicit arguments (arrays like `d:f32[c]`)

3. **Missing `_extract_implicit_args` function**: This function extracts the shape values from the explicit array arguments and creates the implicit scalar arguments that should be passed to pjit.

4. **Missing infrastructure changes in `common_infer_params`**: The gold standard extensively refactors this function to:
   - Rename `args_flat` to `explicit_args` to distinguish from full args
   - Compute `implicit_args` from shape dimensions
   - Concatenate `implicit_args + explicit_args` to form the complete argument list
   - Adjust sharding and donation tracking accordingly

### Comparison with Gold Standard Solution

**Agent's approach (incomplete):**
- Only modified the pjit staging rule and abstract_eval
- Added DeBruijn index handling for shape references
- Missing all the input argument processing

**Gold standard approach (complete):**
- Adds `abstracted_axes` parameter threading through API layers
- Implements `_flat_axes_specs` to process abstracted_axes
- Calls `pe.infer_lambda_input_type` to compute input types with shape variables
- Implements `_extract_implicit_args` to extract shape values
- Refactors argument handling to separate implicit vs explicit args
- Updates the staging rule to handle the expanded argument list

### How the Test Could Be Fixed

To fix this test, the agent's solution needs to add the missing infrastructure:

1. Add `abstracted_axes` to `PjitInfo` namedtuple
2. Thread `abstracted_axes` through the API (from jit → pjit → common_infer_params)
3. Implement `_flat_axes_specs` function to process abstracted_axes specifications
4. Call `pe.infer_lambda_input_type(axes_specs, explicit_args)` to get the full input type
5. Implement `_extract_implicit_args` to extract shape variables from array shapes
6. Concatenate implicit and explicit args before calling pjit
7. Update the staging rule to handle the expanded input list

### Clarity in Issue Description

The issue description (lines 86-104 in issue.txt) explicitly mentions this requirement:

> "When a jit with `abstracted_axes` gets staged through `make_jaxpr`:
> The resulting jaxpr should have a pjit equation that receives both: shape variable (explicit arg) and array."

The requirement is clear, but the complexity of the implementation (needing to refactor argument handling throughout the pjit infrastructure) was perhaps underestimated. The issue could be clearer by explicitly stating:
- Shape variables become additional implicit scalar inputs that appear BEFORE array inputs
- The pjit calling convention changes from `pjit[...](array)` to `pjit[...](shape_var, array)`
- This requires changes to argument processing, not just the staging rule

---

## Test 2: test_jit_abstracted_axes_return_polymorphic_shape

### Expected Output
The test expects the pjit equation to have TWO invars:
```python
three, a_ = e.invars
# three is Literal(3) - the shape variable
# a_ is the array input
```

Expected jaxpr:
```
{ lambda ; a:i32[3]. let
    b:i32[3] = pjit[
      jaxpr={ lambda ; c:i32[] d:i32[c]. let  in (d,) }
      name=<lambda>
    ] 3 a     # <-- TWO inputs
  in (b,) }
```

### Actual Output
Only ONE invar is present:
```python
e.invars = [a]  # ValueError: not enough values to unpack (expected 2, got 1)
```

### Analysis of Why the Test Fails

This is the exact same root cause as Test 1. The agent's solution doesn't create the implicit shape variable argument (the literal `3`), so the pjit equation only receives the array `a`.

The test is specifically checking that when `abstracted_axes=('n',)` is used, the staged pjit should receive:
1. The concrete shape value (3) as an explicit literal input
2. The array with that shape

This allows the inner jaxpr to have a polymorphic signature `lambda ; c:i32[] d:i32[c]` while the outer call site provides the concrete value.

### Comparison with Gold Standard Solution

The gold standard handles this by:
1. Calling `pe.infer_lambda_input_type` which analyzes the abstracted_axes spec and determines that the first dimension of `x` should be abstracted
2. Creating an implicit argument for this dimension
3. Extracting the value (3) from the array's shape
4. Passing both the shape value and the array to pjit

The agent's solution completely skips this processing.

### How the Test Could Be Fixed

Same as Test 1 - need to implement the complete abstracted_axes infrastructure.

### Clarity in Issue Description

The issue is clear about this (lines 30-33):

> "When using `abstracted_axes`, shape vars become scalar integer inputs appearing BEFORE array inputs in `jaxpr.in_avals`."

However, it could be more explicit that this applies to BOTH:
- The inner jaxpr (the function being jit-compiled)
- The outer jaxpr (the staged pjit call)

---

## Test 3: test_closing_over_and_broadcasting_polymorphic_shape

### Expected Output
The test should successfully create a jaxpr where a nested jit closes over a polymorphic shape variable:

```
{ lambda ; a:i32[]. let
    b:f32[a] = bcast[...] 0.0 a
    c:f32[a] = pjit[
      jaxpr={ lambda ; d:i32[] e:f32[d]. let
          f:f32[d] = bcast[...] 0.0 d
          g:f32[d] = add f e
        in (g,) }
      name=g
    ] a b     # <-- The shape variable 'a' is passed to nested jit
  in (c,) }
```

Key expectation: The shape variable `a` from the outer scope should be threaded through to the nested jit.

### Actual Output
The test crashes with a TypeError deep in the tracing machinery:

```
TypeError: 'Var' object cannot be interpreted as an integer
```

This occurs in `broadcasting_shape_rule` during `symbolic_equal_dim` when it tries to check if a dimension equals 1, but encounters a `Var` object (shape variable) instead of a concrete integer.

Full error path:
1. Outer `make_jaxpr(f)(3)` starts tracing
2. Creates `x = jnp.zeros(n)` where `n` is a Var
3. Nested `@jax.jit def g(): return jnp.zeros(n) + x` is called
4. Inside `g`, `jnp.zeros(n)` needs to be created
5. This creates an array with shape `(a,)` where `a` is a Var
6. Then `x` is accessed - it has shape `(a,)` where `a` is a Var from outer trace
7. Addition `jnp.zeros(n) + x` tries to broadcast
8. Broadcasting rule calls `symbolic_equal_dim(d, 1)` to check if dims are 1
9. `_dim_handler_and_canonical` tries `operator.index(d)` on a Var object
10. CRASH - Var objects can't be converted to integers

### Analysis of Why the Test Fails

This failure has TWO root causes:

**Root Cause 1: Missing abstracted_axes infrastructure** (same as Tests 1 & 2)

The nested jit should receive the shape variable as an explicit argument, but the agent's solution doesn't implement this. The nested pjit should be called as `pjit[...](a, b)` but is only called as `pjit[...](b)`.

**Root Cause 2: Shape variables not properly lifted in nested contexts**

Even if the infrastructure existed, there's an additional issue: When the nested jit traces its body, shape variables from the outer trace need to be properly "lifted" into the inner trace context. The agent added calls to `_lift_tracers_in_aval` in `new_arg` and `_new_const`, but this isn't working correctly.

The problem is that when `jnp.zeros(n)` is executed inside the nested jit:
- `n` is a `Var` object from the OUTER trace
- It needs to be lifted/converted to a tracer in the INNER trace
- But somehow it remains as a raw Var object
- This Var then gets embedded in the shape of arrays
- When these arrays are used in operations, the shape checking code encounters Var objects where it expects integers or registered shape types

The gold standard solution handles this by:
1. Only calling `_lift_tracers_in_aval` in `new_const` (NOT in `new_arg`)
2. The lifting happens at the right time in the tracing pipeline
3. The `sublift` method properly handles tracers from the same trace level

The agent added lifting in `new_arg` as well, which might be interfering with the normal lifting flow, or the lifting isn't comprehensive enough.

### Comparison with Gold Standard Solution

**Agent's changes to partial_eval.py:**
```python
def new_arg(self, aval):
    aval = self._lift_tracers_in_aval(aval)  # ADDED by agent
    ...

def _new_const(self, aval, c):
    aval = self._lift_tracers_in_aval(aval)  # ADDED by agent
    ...
```

**Gold standard changes to partial_eval.py:**
```python
def new_const(self, c):
    tracer = self.frame.constid_to_tracer.get(id(c))
    if tracer is None:
      aval = raise_to_shaped(get_aval(c), weak_type=dtypes.is_weakly_typed(c))
      aval = self._lift_tracers_in_aval(aval)  # ADDED - only in new_const, not _new_const
      tracer = self._new_const(aval, c)
    return tracer
```

The gold standard ONLY adds lifting in `new_const` (the public method), not in `_new_const` (the private helper) or `new_arg`. This is a more targeted fix.

However, the main issue is still the missing abstracted_axes infrastructure. Without properly passing shape variables as arguments to the nested jit, the shape variables can't be properly tracked.

### How the Test Could Be Fixed

1. **Primary fix**: Implement the complete abstracted_axes infrastructure (as described in Tests 1 & 2). This will ensure shape variables are properly passed as arguments to nested jits.

2. **Secondary fix**: Correct the placement of `_lift_tracers_in_aval` calls:
   - Remove the call from `new_arg`
   - Remove the call from `_new_const`
   - Add it only in `new_const` (before calling `_new_const`)

3. **Verify shape variable handling**: Ensure that when a nested jit closes over a shape variable from an outer scope, that variable is properly:
   - Detected as a closure variable
   - Added to the nested jit's input signature
   - Passed as an argument at the call site

### Clarity in Issue Description

The issue description is somewhat clear about nested jit (lines 40-78), giving specific examples:

> "Basically, shape variables from outer context need to be accessible when nested jit closes over dynamically-shaped arrays."

However, it doesn't explicitly explain the mechanism:
- Shape variables must be passed as arguments (not magically closed over)
- The nested jit must have these shape variables in its input signature
- The calling convention must be updated to pass them

The issue could be clearer by stating:
> "When a nested jit closes over arrays with dynamic shapes, the shape variables must be explicitly passed as arguments to the nested jit. The system should automatically detect these dependencies and add the shape variables to the nested jit's input signature."

---

## Summary of Key Failure Patterns

### Pattern 1: Missing Core Infrastructure (All 3 Tests)

**Problem**: The agent's solution focused on modifying the pjit staging rule and abstract_eval, but completely missed the core infrastructure changes needed in `common_infer_params` to handle `abstracted_axes`.

**What's Missing**:
1. `_flat_axes_specs(abstracted_axes, *args)` - Processes abstracted_axes specifications
2. `pe.infer_lambda_input_type(axes_specs, explicit_args)` - Computes input types with shape variables
3. `_extract_implicit_args(in_type, explicit_args)` - Extracts shape values from array shapes
4. Threading `abstracted_axes` parameter through API layers (jit → pjit → common_infer_params)
5. Refactoring to separate implicit args (shape variables) from explicit args (user-provided arrays)
6. Concatenating `[*implicit_args, *explicit_args]` to form complete argument list

**Impact**: Without this infrastructure:
- Shape variables are never extracted from array shapes
- Shape variables are never passed as implicit arguments to pjit
- The pjit equation has the wrong number of invars (missing shape variables)
- Tests 1 and 2 fail with assertion errors about invar count
- Test 3 fails because nested jits don't receive shape variables

### Pattern 2: Incomplete Understanding of Calling Convention (Tests 1 & 2)

**Problem**: The agent didn't understand that `abstracted_axes` fundamentally changes the calling convention of pjit from:
```python
pjit[jaxpr=...](array)
```
to:
```python
pjit[jaxpr=...](shape_var1, shape_var2, ..., array)
```

**Evidence**: The agent's staging rule and abstract_eval correctly handle DeBruijn indices (InDBIdx/OutDBIdx) for referencing shape variables in output shapes, but never creates those shape variables as inputs in the first place.

**Impact**: The pjit equations are structurally incorrect - they're missing the shape variable inputs that the inner jaxpr expects.

### Pattern 3: Incorrect Placement of Helper Code (Test 3)

**Problem**: The agent added `_lift_tracers_in_aval` calls in multiple places (`new_arg` and `_new_const`), while the gold standard only adds it in one place (`new_const`).

**Why This Matters**: The tracing infrastructure has carefully designed control flow:
- `new_const` is the public API for creating constant tracers
- `_new_const` is a private helper that does the actual work
- Adding lifting in multiple places can cause tracers to be lifted multiple times or at the wrong stage

**Impact**: Combined with the missing infrastructure, this leads to shape variables not being properly lifted in nested tracing contexts, causing the TypeError when operations try to use Var objects as if they were integers.

### Pattern 4: Focus on Symptoms Rather Than Root Causes

**Problem**: The agent's solution shows evidence of addressing symptoms (DeBruijn indices for shape references, lifting tracers) without addressing the root cause (missing argument processing infrastructure).

**Evidence**:
- Added sophisticated DeBruijn index handling in abstract_eval and staging rule
- Added tracer lifting in multiple locations
- But never added the code to create implicit arguments in the first place

**Impact**: The solution is like building a sophisticated routing system for packages without ever creating the packages to route. The infrastructure to handle shape variables in outputs exists, but the infrastructure to create shape variables as inputs doesn't.

### Key Insight

The gold standard solution makes ~400 lines of changes to `_src/pjit.py`, including major refactoring of argument handling. The agent made only ~50 lines of changes, focusing on the final stages (staging and abstract_eval) while ignoring the earlier stages (argument processing and type inference).

This is a case where the agent tried to solve a complex problem with minimal changes, when the problem actually required comprehensive refactoring. The issue description gave good examples of what should work, but perhaps didn't emphasize enough that implementing this requires changes throughout the pjit pipeline, not just at the staging boundary.

### Recommendations for Clearer Issue Descriptions

Future issues should explicitly state:
1. Which components need to be modified (not just what behavior should change)
2. The high-level algorithm/flow (e.g., "extract shape variables, add them as implicit args, thread them through tracing")
3. Key invariants (e.g., "shape variables always appear before array arguments")
4. The relationship between different layers (e.g., "the outer calling convention differs from the inner jaxpr signature")
5. Whether existing helper functions should be used (e.g., "use pe.infer_lambda_input_type to compute input types")