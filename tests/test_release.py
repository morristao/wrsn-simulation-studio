"""Release checks: frozen checkpoints, world construction and one live decision.

Run with ``python -m pytest tests`` or ``python tests/test_release.py``.
"""
import os
import sys

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import hashlib  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402

from lpbts import episodes as E, worlds as W  # noqa: E402
from lpbts.strategy import LPBTSStrategy  # noqa: E402

POLICY_SHA = "0ce2ab972f121ca9b2581aeabf0f2bf1fcf65c605fc8f761943a778405b7ab74"
CRITIC_SHA = "0153e2560ea6aaf324ad9492fd3a90a2c4c4aec61e7e50a052f90e5d68d2d51c"


def test_checkpoints_are_the_paper_checkpoints():
    assert E.sha256_of(E.DEFAULT_POLICY) == POLICY_SHA
    assert E.sha256_of(E.DEFAULT_CRITIC) == CRITIC_SHA
    assert sum(p.numel() for p in E.load_policy().parameters()) == 39681
    assert sum(p.numel() for p in E.load_critic().parameters()) == 30593


def test_confirmatory_world_is_reproduced():
    # world 3 of the paper's sealed confirmatory bank (seed 603)
    w = W.generate_world(603, "final_bank-central-confirmatory-3")
    rows = [(round(s["position"][0], 9), round(s["position"][1], 9), round(s["initial_energy"], 9))
            for s in w["sensors"]]
    assert hashlib.sha256(json.dumps(rows).encode()).hexdigest() == \
        "49d2299eb060c57e713b605a75de8867afc1772dd1a703e2ad745ff58f8ee7f2"
    reference = json.loads(Path(__file__).with_name('fixtures').joinpath('world_603.json').read_text())
    assert reference['scenario_sha256'] == '9d58858cc64214852db9042e0d47dd450dcb2ec3ce9b6090da94c33495483bbf'
    W.validate_scenario(reference)
    W.validate_scenario(w)

    # NumPy's uniform arithmetic differs by a few ulps on arm64 vs x86_64,
    # even at the same pinned version. Check the entire realized world, not
    # just the rounded sensor rows, and preserve the original sealed bytes.
    def compare(actual, expected):
        if isinstance(expected, dict):
            assert actual.keys() == expected.keys()
            for key in expected:
                if key != 'scenario_sha256':
                    compare(actual[key], expected[key])
        elif isinstance(expected, list):
            assert len(actual) == len(expected)
            for left, right in zip(actual, expected):
                compare(left, right)
        elif isinstance(expected, float):
            assert abs(actual - expected) <= 1e-12
        else:
            assert actual == expected

    compare(w, reference)
    assert W.generate_world(603, 'final_bank-central-confirmatory-3') == w
    sim = W.build_world_simulator(reference, LPBTSStrategy, {'policy': E.load_policy(), 'critic': E.load_critic()})
    assert W.physical_fingerprint(sim, reference, horizon=W.HORIZON) == \
        '56b9f62186dca893632df69b6c23589ca6844f90041b6f7446aab9ba3c233bd1'


def test_first_decision_on_sealed_reference_world():
    # Exercise the shipped application's world, without platform-dependent
    # spring-layout training geometry (training is outside this release).
    torch.set_num_threads(1)
    world = json.loads(Path(__file__).with_name('fixtures').joinpath('world_603.json').read_text())
    row = E.run_world_episode(world, E.load_policy(), E.load_critic(),
                             config={'edge_budget': 64}, horizon=50.0, keep_traces=True)
    first = row["traces"][0]
    assert first["M"] == 1250
    assert first["unique_k"] <= 32
    assert first["search"]["edge_tokens"] >= 64
    assert row["fallback"] == 0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
