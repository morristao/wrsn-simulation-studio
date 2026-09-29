#!/usr/bin/env python3
"""Alive-AUC: normalized area under the fraction-of-alive-sensors curve.

This module is pure instrumentation.  It reads the heartbeat time series the
simulator already records and derives a scalar; it never touches simulator
state, method decisions, or physics.

NUMERICAL CONTRACT (explicit and frozen)
----------------------------------------
Let the horizon be ``[0, T]`` and let the heartbeat samples be
``(t_k, a_k)`` where ``a_k`` is the number of sensors alive at time ``t_k``
after that heartbeat's energy deduction, and ``N`` is the sensor count at
``t=0``.  Define the alive fraction ``f_k = a_k / N``.

1. **Boundary at t=0.** The simulator emits its first heartbeat at ``t=0``
   before any energy has been drained, so ``f_0 = 1`` by construction. No
   synthetic origin sample is inserted.

2. **Integration rule.** Trapezoidal integration over consecutive samples:
   ``A = sum_k (t_{k+1} - t_k) * (f_k + f_{k+1}) / 2``. The alive fraction is
   a right-continuous step function in truth, but deaths are only observable
   at heartbeat resolution; the trapezoid is the standard unbiased choice
   between two observations and, at the fixed 1.0 s heartbeat used here,
   differs from the left/right Riemann sums by at most one heartbeat's worth
   of a single death.

3. **Terminal handling.** A run can stop before ``T`` because the event queue
   drains or the next event would exceed the horizon. The alive fraction is
   held constant at its last observed value ``f_last`` from ``t_last`` to
   ``T``, contributing ``(T - t_last) * f_last``. This is the correct
   physical extrapolation only when no further deaths were scheduled, so the
   result records ``extrapolated_fraction`` — the share of the horizon
   covered by that hold — and callers must reject a row whose extrapolated
   share exceeds their tolerance rather than silently trusting it.

4. **Time normalization.** ``Alive_AUC = A_total / T`` where ``A_total``
   includes the terminal hold. Hence ``Alive_AUC == 1.0`` exactly when every
   sensor is alive for the whole horizon, and ``0.0`` when all sensors are
   dead from ``t=0``.

5. **Degenerate input.** Zero sensors, a non-positive horizon, or an empty
   sample series is an error, never a silently-zero metric.

The value is dimensionless and lies in ``[0, 1]``.
"""
from __future__ import annotations

from typing import Any, Sequence

SCHEMA_VERSION = "alive_auc_v1"


class AliveAUCError(ValueError):
    """Raised when the alive series cannot yield a defensible Alive-AUC."""


def alive_auc(
    times: Sequence[float],
    alive_counts: Sequence[float],
    *,
    sensor_count: int,
    horizon: float,
) -> dict[str, Any]:
    """Compute Alive-AUC from a heartbeat series. See the module contract."""
    if sensor_count <= 0:
        raise AliveAUCError("sensor_count must be positive")
    if not (horizon > 0.0):
        raise AliveAUCError("horizon must be positive")
    if len(times) != len(alive_counts):
        raise AliveAUCError("time and alive series lengths differ")
    if not times:
        raise AliveAUCError("alive series is empty")

    pairs: list[tuple[float, float]] = []
    for time_value, alive in zip(times, alive_counts):
        time_value = float(time_value)
        alive = float(alive)
        if time_value < 0.0:
            raise AliveAUCError("negative sample time")
        if alive < 0.0 or alive > sensor_count:
            raise AliveAUCError(f"alive count {alive} outside [0, {sensor_count}]")
        if time_value > horizon:
            # Samples past the horizon are out of scope for this endpoint.
            continue
        pairs.append((time_value, alive / sensor_count))
    if not pairs:
        raise AliveAUCError("no samples inside the horizon")
    pairs.sort(key=lambda item: item[0])
    for earlier, later in zip(pairs, pairs[1:]):
        if later[0] == earlier[0] and later[1] != earlier[1]:
            raise AliveAUCError("conflicting alive values at one sample time")

    area = 0.0
    for (t0, f0), (t1, f1) in zip(pairs, pairs[1:]):
        area += (t1 - t0) * (f0 + f1) / 2.0

    last_time, last_fraction = pairs[-1]
    tail = horizon - last_time
    if tail < 0.0:
        tail = 0.0
    area += tail * last_fraction

    value = area / horizon
    # Guard against float drift only; a real out-of-range value is a bug.
    if not (-1e-9 <= value <= 1.0 + 1e-9):
        raise AliveAUCError(f"Alive-AUC {value} outside [0, 1]")
    value = min(1.0, max(0.0, value))
    return {
        "schema_version": SCHEMA_VERSION,
        "alive_auc": value,
        "horizon": float(horizon),
        "sensor_count": int(sensor_count),
        "sample_count": len(pairs),
        "first_sample_time": pairs[0][0],
        "last_sample_time": last_time,
        "final_alive_fraction": last_fraction,
        "extrapolated_seconds": tail,
        "extrapolated_fraction": tail / horizon,
        "integration": "trapezoid_with_terminal_hold",
    }


def alive_auc_from_logger(data_logger: Any, *, sensor_count: int, horizon: float) -> dict[str, Any]:
    """Read the already-recorded heartbeat series off a simulator's logger.

    ``MultiDataLogger`` delegates to ``.total``; both expose the same two
    index-aligned histories, appended together in ``HeartbeatEvent``.
    """
    source = getattr(data_logger, "total", data_logger)
    times = getattr(source, "cost_time_history", None)
    alive = getattr(source, "live_sensor_num_history", None)
    if times is None or alive is None:
        raise AliveAUCError("logger does not expose the heartbeat alive series")
    return alive_auc(list(times), list(alive), sensor_count=sensor_count, horizon=horizon)
