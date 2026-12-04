"""Streamed square-root horizon search with an uncompressed first-stage root.

The Stage, Result, stopping rules, and trajectory recovery are shared with
prefix_lqr. SciPy provides the double-precision LAPACK routines.
"""
import numpy as np
from scipy.linalg.lapack import dgeqrf, dgetrf, dgetrs, dtrtrs

if __package__:
    from .prefix_lqr import Result, Stage, recover_trajectory
else:
    from prefix_lqr import Result, Stage, recover_trajectory


def search(x0, stages, min_horizon, time_price, stopping="prefix"):
    """Return the shortest minimizing horizon using the reference numerical guard."""
    if min_horizon < 1 or min_horizon != int(min_horizon):
        raise ValueError("min_horizon must be a positive integer")
    if not np.isfinite(time_price) or time_price < 0:
        raise ValueError("time_price must be finite and nonnegative")
    if stopping not in ("prefix", "time", "off"):
        raise ValueError("unknown stopping rule")

    mean = np.asarray(x0, dtype=float).copy()
    n = mean.size
    root = np.zeros((n, n))
    lower = np.tri(n, dtype=bool)
    state_identity = np.eye(n)
    joint = np.empty((0, 0), order="F")
    terminal = np.empty((0, 0), order="F")
    last_factor = None
    prefix_cost = 0.0
    best_cost = np.inf
    best_horizon = None

    for t, stage in enumerate(stages, start=1):
        rows = stage.H.shape[0]
        inputs = stage.B.shape[1]
        # In whitened coordinates the new control contributes B @ inv(Lr).
        # Content comparison also detects changes to a reused, mutable array.
        Lr = np.asarray(stage.Lr, dtype=float)
        key = (Lr.shape, Lr.tobytes())
        if key != last_factor:
            if Lr.shape != (inputs, inputs):
                raise ValueError("Lr must be square and match the number of inputs")
            diagonal = Lr.diagonal().copy()
            if np.count_nonzero(Lr) == np.count_nonzero(diagonal):
                if np.any(diagonal == 0):
                    raise np.linalg.LinAlgError("singular input factor")
            else:
                diagonal = None
                lu, piv, info = dgetrf(Lr)
                if info:
                    raise np.linalg.LinAlgError("singular input factor")
            last_factor = key

        # Start with the latent factors for (measurement, next state):
        #     [ I  H S     0       ]
        #     [ 0  A S  B inv(Lr)  ].
        # QR of its transpose gives upper blocks U11, U12, U22. Thus U11.T
        # whitens the measurement, U12.T updates the predicted state, and
        # U22.T is the conditional predicted root even if reachability is singular.
        if t == 1 and inputs <= n:
            # The initial state is known: the measurement is independent of every
            # control. Store B inv(Lr) directly in the first latent columns.
            if rows:
                residual = stage.y - stage.H @ mean
                prefix_cost += .5 * (residual @ residual)
            mean = stage.A @ mean + stage.a
            if inputs and diagonal is not None:
                root[:, :inputs] = stage.B / diagonal
            elif inputs:
                input_transpose, info = dgetrs(lu, piv, stage.B.T, trans=1)
                if info:
                    raise np.linalg.LinAlgError("input whitening failed")
                root[:, :inputs] = input_transpose.T
        else:
            width = rows + n
            shape = (width + inputs, width)
            if joint.shape != shape:
                joint = np.empty(shape, dtype=float, order="F")
                observation_identity = np.eye(rows)
            joint.fill(0)
            if rows:
                joint[:rows, :rows] = observation_identity
                joint[rows:width, :rows] = (stage.H @ root).T
                error = stage.y - stage.H @ mean
            joint[rows:width, rows:] = (stage.A @ root).T
            if inputs:
                if diagonal is not None:
                    joint[width:, rows:] = stage.B.T / diagonal[:, None]
                else:
                    input_transpose, info = dgetrs(lu, piv, stage.B.T, trans=1)
                    if info:
                        raise np.linalg.LinAlgError("input whitening failed")
                    joint[width:, rows:] = input_transpose
            upper = joint
            if width:
                upper, _, _, info = dgeqrf(joint, overwrite_a=True)
                if info:
                    raise np.linalg.LinAlgError("joint QR failed")
            mean = stage.A @ mean + stage.a
            if rows:
                residual, info = dtrtrs(upper[:rows, :rows], error, trans=1, overwrite_b=1)
                if info:
                    raise np.linalg.LinAlgError("singular measurement factor")
                prefix_cost += .5 * (residual @ residual)
                mean += upper[:rows, rows:].T @ residual
            # The upper triangle holds R; the remaining entries store reflectors.
            if t == 2:
                root.fill(0)  # the first-stage root need not be triangular
            np.copyto(root, upper[rows:width, rows:].T, where=lower)
        if t < min_horizon:
            continue

        error = stage.d - stage.C @ mean
        terminal_cost = 0.0
        count = error.size
        if count and count >= n:
            # The last R diagonal of [I 0; C S error] is the norm of the
            # least-squares residual after eliminating the n latent variables.
            if terminal.shape != (count + n, n + 1):
                terminal = np.empty((count + n, n + 1), order="F")
            terminal[:n, :n] = state_identity
            terminal[:n, n] = 0.
            terminal[n:, :n] = stage.C @ root
            terminal[n:, n] = error
            factor, _, _, info = dgeqrf(terminal, overwrite_a=True)
            if info:
                raise np.linalg.LinAlgError("terminal QR failed")
            terminal_cost = .5 * factor[n, n] ** 2
        elif count:
            # QR of [I ; (C S).T] avoids normal equations: forming I+D D.T
            # can lose the identity in weak directions when D is large. With
            # fewer measurements than states this system has fewer columns.
            if terminal.shape != (count + n, count):
                terminal = np.empty((count + n, count), order="F")
                terminal_identity = np.eye(count)
            terminal[:count] = terminal_identity
            terminal[count:] = (stage.C @ root).T
            factor, _, _, info = dgeqrf(terminal, overwrite_a=True)
            if info:
                raise np.linalg.LinAlgError("terminal QR failed")
            residual, info = dtrtrs(factor[:count], error, trans=1)
            if info:
                raise np.linalg.LinAlgError("singular terminal factor")
            terminal_cost = .5 * (residual @ residual)
        value = float(prefix_cost + t * time_price + terminal_cost)
        if not np.isfinite(value):
            raise FloatingPointError(f"nonfinite quadratic cost at horizon {t}")
        if value < best_cost:
            best_horizon, best_cost = t, value
        lower_bound = prefix_cost + (t + 1) * time_price
        criterion = lower_bound if stopping == "prefix" else (t + 1) * time_price
        margin = 1e-11 * max(1., abs(best_cost), abs(criterion))
        if stopping != "off" and criterion > best_cost + margin:
            break

    if best_horizon is None:
        raise ValueError("the stage stream ended before min_horizon")
    return Result(best_horizon, best_cost, t, float(prefix_cost), float(lower_bound))
