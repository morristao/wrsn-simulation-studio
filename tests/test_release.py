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

import numpy as np  # noqa: E402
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
    if int(np.__version__.split(".")[0]) >= 2:
        # bit-exact with numpy >= 2 (numpy 1.x differs in the last ulp of the energies)
        assert w["scenario_sha256"] == "9d58858cc64214852db9042e0d47dd450dcb2ec3ce9b6090da94c33495483bbf"
        sim = W.build_world_simulator(w, LPBTSStrategy, {"policy": E.load_policy(), "critic": E.load_critic()})
        assert W.physical_fingerprint(sim, w, horizon=W.HORIZON) == \
            "56b9f62186dca893632df69b6c23589ca6844f90041b6f7446aab9ba3c233bd1"


def test_first_decision_on_training_scenario():
    # the first root's candidate universe is a pure function of the seed
    torch.set_num_threads(1)
    row = E.run_training_episode(900, E.load_policy(), E.load_critic(),
                                 config={"edge_budget": 64}, sim_time=50.0)
    first = row["traces"][0]
    assert first["M"] == 2351
    assert first["unique_k"] <= 32
    assert first["search"]["edge_tokens"] >= 64
    assert row["fallback"] == 0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
