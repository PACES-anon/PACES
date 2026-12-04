# Numerical contract of the native PiPER checker

The native checker specializes the existing binary64 certificate to six active axes, the horizon grid 4 through 12, the published cost weights, and the original primal and torque error allowances. Both implementations call the same Python/SciPy QP routine on the same lifted model at each evaluated horizon. The incumbent is the first candidate attaining the smallest canonical score. The result includes the canonical candidate's complete returned torque array. [Original proof and error budget](../piper_screening/certificate.md) · [Native implementation](kernel.c) · [Integration and build](second.py)

## Which calculations can exclude a horizon?

| Calculation | Role in the search |
| --- | --- |
| Endpoint effort and the zero-relative-torque trial cost | Decide whether to pay for a prefix check. Rounding in either hint can cause extra solves or extra certification work. Neither hint can end the scan. |
| Static time floor | Reuse the original two downward roundings of the horizon price, keyed by the horizon grid, time price and period. |
| Common bounds on the model and environment | Before using a bound to stop, check dimensions and the caps on all lifted coefficients, initial predictions, references, bias, and motor bounds. On the current thread require round-to-nearest and gradual underflow. An unsupported request completes the scan. |
| Dual floor at prefix length 4 or 8 | The original SciPy proposal produces any representable dual vector. Native code evaluates its guarded dual objective. A failed proposal contributes zero. |
| Incumbent upper bound | Check the returned motor commands and interval enclosures of each predicted joint position. Compute an upward cost enclosure and take the maximum of that value and the canonical score. Failed or ambiguous feasibility yields positive infinity. |

The only early exit requires a validated suffix lower bound strictly greater than this feasible upper bound. A tie continues enumeration. Unsupported buffer formats or noncanonical grids at the gate use the canonical full scan. A required native library must be built before the timed experiment. The formal entry point reports its build provenance.

## Evaluation of the enclosures

For a common running prefix with tracking error $e+Sv$, running weight matrix $W$, and torque price $r$, the relaxed dual objective of any $y$ is

$$2y^Te-y^TW^{-1}y-\lVert S^Ty\rVert_2^2/r.$$

The C loop accumulates both $S^Ty$ and its nonnegative magnitude envelope $|S|^T|y|$ in increasing row order. The signed products may cancel. The magnitude envelope bounds their accumulation error. Each component of $|S^Ty|$ is enlarged with the same additive pad and an upward neighbor as in the original proof. The penalties for the one-norms of $y$ and $S^Ty$ use the original state and torque reconstruction allowances $2^{-27}$ and $2^{-42}$. The final guarded signed subtraction yields the certified running floor. Prefixes have at most 96 residual components and 42 control components. Prefix or incumbent values derived from the current lifted model are retained only within that request.

The incumbent reconstruction uses bias-relative torques from the actual returned queue, a separate dot product per state component, and the canonical common terminal target. Each dot has at most 72 products. Every running or terminal residual magnitude and effort magnitude is enlarged and rounded upward before squaring. Joint enclosures receive an outward neighbor at both ends. The nonnegative cost sum and final upward rounding enclose the feasible witness cost. At most 144 weighted terms enter the running state sum. The native product-and-sum order may differ from the vectorized reductions in NumPy. For either order the standard absolute-error bound is controlled by the sum of the absolute products. Native witness reductions use $g=2^{-39}$, twice the original $2^{-40}$ guard. The assumptions on lifted coefficient magnitudes, normal rounding, subnormal errors and the additive pad $2^{-970}$ are otherwise identical. The outer two-term combination of a validated floor and time price is the existing Python operation with its original guard.

The compiler uses C11 with ordinary binary64, contraction disabled and fast math disabled. The kernel checks the compile-time radix, mantissa, exponent range and intermediate evaluation width. Immediately before the first possible pruning check within each request, the calling thread must pass the active rounding-mode and computed subnormal checks. The input and output buffers are native-double Python buffers. Scalar loads use their declared strides and accept unaligned data. The build cache keys include compiler flags, Python ABI, architecture and C source hash. The loader verifies the flags, source hash and binary digest against the build manifest.

The decision claim has the same scope as the canonical certificate. It applies to a frozen request for which exhaustive enumeration returns normally, under IEEE binary64 assumptions and the published numerical parameters. A different start state, actuation delay, or reference can legitimately change a later closed-loop planning input.
