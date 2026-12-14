"""Opt-in LP-BTS strategy for the isolated S1/S2/S3 selector comparison."""
from __future__ import annotations

from .coverage_selectors import (
    CoverageSelectorGenerator,
    DEFAULT_SATURATION_ETA,
    DEFAULT_SELECTOR_CAP,
    DEFAULT_TTD_FLOOR_SECONDS,
)
from .strategy import LPBTSStrategy


class CoverageSelectorStrategy(LPBTSStrategy):
    """Frozen LP-BTS with only its candidate universe replaced by S1/S2/S3."""

    def __init__(self, simulator, kwargs):
        kwargs = dict(kwargs or {})
        super().__init__(simulator, kwargs)
        self.selector_method = str(kwargs["selector_method"])
        self.selector_cap = int(kwargs.get("selector_cap", DEFAULT_SELECTOR_CAP))
        self.ttd_floor_seconds = float(
            kwargs.get("ttd_floor_seconds", DEFAULT_TTD_FLOOR_SECONDS)
        )
        self.saturation_eta = float(
            kwargs.get("saturation_eta", DEFAULT_SATURATION_ETA)
        )
        self.generator = CoverageSelectorGenerator(
            self.generator,
            self.selector_method,
            cap=self.selector_cap,
            ttd_floor_seconds=self.ttd_floor_seconds,
            saturation_eta=self.saturation_eta,
        )
        self.search_env.candidate_generator = self.generator

    def select_next_sensor_to_charge(self, charger, sensors):
        self.generator.begin_decision()
        previous = len(self.traces)
        target = super().select_next_sensor_to_charge(charger, sensors)
        if len(self.traces) > previous:
            self.traces[-1]["coverage_selector"] = self.generator.decision_summary()
        return target


__all__ = ["CoverageSelectorStrategy"]
