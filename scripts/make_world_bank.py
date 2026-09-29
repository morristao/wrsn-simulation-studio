#!/usr/bin/env python3
"""Generate a bank of sealed evaluation worlds (central physics by default).

The paper's sealed confirmatory bank:
    python scripts/make_world_bank.py --seed-base 600 --worlds 30 \
        --id-prefix final_bank-central-confirmatory --out banks/confirmatory.json

Physics factors can be changed for sensitivity studies, e.g.
    --set consumption_rate=0.005 --set sensor_count=300
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

from lpbts import worlds as W  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed-base", type=int, required=True)
    ap.add_argument("--worlds", type=int, default=30)
    ap.add_argument("--id-prefix", default="lpbts-central")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help=f"override a physics factor; keys: {', '.join(sorted(W.CENTRAL))}")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    physics = dict(W.CENTRAL)
    for item in a.set:
        key, value = item.split("=", 1)
        if key not in physics:
            raise SystemExit(f"unknown physics key {key!r}")
        physics[key] = json.loads(value)
    bank = W.generate_bank(a.seed_base, a.worlds, a.id_prefix, physics)
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(bank, indent=1, sort_keys=True) + "\n")
    print(f"wrote {out}  bank_sha256={bank['bank_sha256']}")
    for k, w in enumerate(bank["worlds"]):
        print(f"  seed {a.seed_base + k}: {w['scenario_sha256']}")


if __name__ == "__main__":
    main()
