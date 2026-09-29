"""Side-effect-free simulator constants.

``config_value(name)`` prefers the live ``config`` module (so per-episode
overrides written by the scenario builders are observed) and falls back to
the canonical values defined here.
"""
from __future__ import annotations

import sys
from typing import Any

BASE_STATION_CHARGING_POWER = 50   # W, base-station recharge power for the charger


class MissingSimulatorConstantError(AttributeError):
    """Raised when a constant is available from neither the live config nor here."""


def config_value(name: str) -> Any:
    live = sys.modules.get("config")
    if live is not None:
        sentinel = object()
        value = getattr(live, name, sentinel)
        if value is not sentinel:
            return value
    canonical = globals().get(name, None)
    if canonical is not None:
        return canonical
    raise MissingSimulatorConstantError(f"simulator constant {name!r} is not defined")
