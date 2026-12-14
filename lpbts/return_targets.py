"""Outcome targets for unified self-play value learning.

The value target is the *remaining contribution* to the episode's normalized
Alive-AUC, not the same terminal-survival label copied onto every state.  For a
decision at time ``t`` in an episode of horizon ``T`` it is

``(1 / T) * integral_t^T alive_fraction(u) du``.

This is an undiscounted reward-to-go: it varies with both the current survival
state and the time remaining, and it agrees with the reported Alive-AUC when
evaluated at ``t=0``.  It is calculated after an exact episode finishes and is
never used to alter live simulator physics.
"""
from __future__ import annotations

from bisect import bisect_right
from typing import Iterable

import numpy as np


def _normalized_series(times: Iterable[float], alive_counts: Iterable[float], sensor_count: int,
                       horizon: float) -> tuple[np.ndarray, np.ndarray]:
    if sensor_count <= 0 or horizon <= 0.0:
        raise ValueError("sensor_count and horizon must be positive")
    x = np.asarray(list(times), dtype=np.float64)
    y = np.asarray(list(alive_counts), dtype=np.float64) / sensor_count
    if len(x) == 0 or len(x) != len(y):
        raise ValueError("heartbeat histories must be non-empty and aligned")
    if np.any(np.diff(x) < 0.0):
        raise ValueError("heartbeat times must be sorted")
    keep = x <= horizon
    x, y = x[keep], y[keep]
    if len(x) == 0:
        raise ValueError("no heartbeat samples inside horizon")
    if np.any((y < -1e-9) | (y > 1.0 + 1e-9)):
        raise ValueError("alive fractions outside [0, 1]")
    return x, np.clip(y, 0.0, 1.0)


def future_alive_auc_return(times: Iterable[float], alive_counts: Iterable[float], *,
                            sensor_count: int, horizon: float, start_time: float) -> float:
    """Return the normalized Alive-AUC contribution on ``[start_time, horizon]``.

    The integration convention matches :mod:`alive_auc`: linear interpolation
    between one-second heartbeat observations and a constant terminal hold.
    Dividing by the original horizon, rather than ``horizon - start_time``,
    makes elapsed time part of the return and therefore discourages actions
    that preserve a high local alive fraction by consuming excessive time.
    """
    x, y = _normalized_series(times, alive_counts, sensor_count, horizon)
    start = min(max(float(start_time), 0.0), float(horizon))
    if start >= horizon:
        return 0.0
    index = bisect_right(x.tolist(), start)
    if index == 0:
        value = y[0]
    elif index >= len(x):
        value = y[-1]
    else:
        left, right = x[index - 1], x[index]
        ratio = (start - left) / max(right - left, 1e-12)
        value = y[index - 1] + ratio * (y[index] - y[index - 1])
    tail_x = np.concatenate(([start], x[index:], [horizon]))
    tail_y = np.concatenate(([value], y[index:], [y[-1]]))
    # Duplicate endpoints are harmless only when their values agree.  Collapse
    # them so numpy integration does not obscure an accidental zero interval.
    unique_x, positions = np.unique(tail_x, return_index=True)
    tail_y = tail_y[positions]
    area = float(np.trapezoid(tail_y, unique_x))
    result = area / horizon
    if not (-1e-9 <= result <= 1.0 + 1e-9):
        raise AssertionError("future Alive-AUC target outside [0, 1]")
    return min(1.0, max(0.0, result))


def attach_future_alive_auc_targets(traces: list[dict], *, times: Iterable[float],
                                    alive_counts: Iterable[float], sensor_count: int,
                                    horizon: float, terminal_survival: float) -> None:
    """Attach immutable post-episode supervision to each decision trace."""
    for trace in traces:
        target = future_alive_auc_return(
            times, alive_counts, sensor_count=sensor_count, horizon=horizon,
            start_time=float(trace["sim_time"]),
        )
        trace["training_targets"] = {
            "schema": "lpbts_unified_value_target_v1",
            "name": "future_alive_auc_return",
            "value": target,
            "horizon": float(horizon),
            "decision_time": float(trace["sim_time"]),
            "terminal_survival": float(terminal_survival),
        }


__all__ = ["attach_future_alive_auc_targets", "future_alive_auc_return"]
