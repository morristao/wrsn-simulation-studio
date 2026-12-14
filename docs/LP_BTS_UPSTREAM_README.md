> 上游原始文件，保留作為來源說明。下列訓練指令與研究目錄屬於 [LP-BTS 上游](https://github.com/morristao/LP-BTS/tree/0a5bd7b3472aa62f78fdcd05679a48e9fc754cb8)；Studio 的啟動與檔案範圍請參考主 README。

# LP-BTS: Learning-Guided Planning for One-to-Many Mobile Charging

Code and frozen checkpoints for **LP-BTS** (Learning-guided Planning with Budgeted
Tree Search), from the paper

> **Learning-Guided Planning in Large Dynamic Action Spaces: Budgeted Tree Search
> for One-to-Many Mobile Charging**
> Liang-Ching Tao and Pi-Chung Wang, National Chung Hsing University (preprint, 2026)

A mobile charger (MC) keeps a wireless rechargeable sensor network (WRSN) alive by
choosing where to stop next. Each stop charges **every** live sensor within its
charging radius at once (one-to-many charging), so the action space is a large,
geometrically structured set of candidate stop points. That set is rebuilt from the
live geometry at every decision: about 1,125 stops at the first decision with 250
sensors, and fewer as sensors die. LP-BTS does not map the state straight to an
action. It combines learning with explicit lookahead:

```
state s_t ──► full stop-point universe C(s_t)  (≈1,125 stops, no cap, no heuristic ranking)
          ──► graph proposal policy π_θ         (one logit per stop, no fixed output head)
          ──► sample K=32 draws from β          (tempered, ε-smoothed; with replacement)
          ──► sampling-corrected prior P_eff
          ──► edge-budget PUCT (B_edge = 2,048 edge tokens per decision)
                 leaves valued by the learned critic V_φ
          ──► commit the most-visited root stop
```

* **Stop-point universe.** Each live sensor's position, midpoints and radius-R circle
  intersections of nearby pairs, and minimum-enclosing-circle centres of nearby
  triples (kNN, k=8). Proposals are merged by quantised coordinates, so an action is
  identified by the physical stop point alone. The recipients of a stop are always
  recomputed from the current state.
* **Networks.** A shared sensor-graph encoder (edge-conditioned message passing over a
  directed kNN graph with k=12, plus one 4-head self-attention layer, width 64). The
  policy scores a candidate set of any size with a shared scorer, so one checkpoint
  applies to any number of stops. Policy: 39,681 parameters. Critic: 30,593 parameters,
  sigmoid output trained to predict the episode's terminal survival.
* **Sampling-corrected prior.**
  β = (1-ε)·π^(1/τ)/Σπ^(1/τ) + ε/M with τ=1 and ε=0.05. With draw frequencies
  β̂ = c/K, the prior is P_eff(a) ∝ (β̂_a/β_a)·π_a over the sampled arms.
* **Edge-budget search.** Each parent→child traversal costs one token, whether the
  child is cached or newly expanded. A simulation that has started always finishes.
  The depth ceiling (16) is a safety limit and never binds. c_puct = 1.5, and the
  planner seed is 300 + the decision index.
* **Training.** First, bootstrap by listwise imitation of a handcrafted stop-point
  MCTS teacher (checkpoint *A*). Then cut the teacher off permanently. Finally, do one
  teacher-free update: the policy is fitted to its own search's root visit
  distributions while the critic stays frozen. At evaluation time only the frozen
  policy and critic run inside the search; there is no teacher, handcrafted prior or
  heuristic evaluator.

## Repository layout

```
lpbts/                  the method
  model.py              ProposalPolicy (π_θ), ValueCritic (V_φ), feature builder
  search.py             node-local proposal sampling + edge-budget PUCT (LPBTSPlanner)
  strategy.py           LPBTSStrategy: plugs the planner into the simulator; frozen config
  episodes.py           checkpoint loading, episode runners
  worlds.py             sealed evaluation worlds (the paper's evaluation protocol)
  scenario.py           seed-generated training scenario
  teacher.py            bootstrap teacher (used for checkpoint A only)
  training.py           shared training utilities
simulator/              event-driven WRSN simulator (top-level modules)
  simulator.py events.py chargers.py sensors.py formulas.py topology.py data_logger.py
  mcts/                 planning state, stop-point search environment, teacher MCTS
  nn/                   stop-point candidate generator
checkpoints/            frozen LP-BTS policy and critic (+ SHA256SUMS)
scripts/                evaluation, world-bank generation, training pipeline
tests/                  release checks
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest tests          # or: python tests/test_release.py
```

CPU only. Python ≥ 3.9 with numpy, torch and networkx. Use numpy ≥ 2 to regenerate
the paper's evaluation worlds bit-exactly; numpy 1.x differs in the last floating-point
digit of the initial sensor energies.

## Evaluate the frozen LP-BTS

The paper evaluates on sealed *worlds*: stored scenario realizations with 250 sensors
placed uniformly in a 1000 m × 1000 m field, initial energies uniform in 20–100 % of
150 J, a base consumption rate of 0.00375 J/s, and one charger (5 m/s, 10 W transmit
power, 30 m radius, 10 kJ battery) starting at the central base station. The horizon
is 30,000 s.

```bash
# one world, generated from its seed
python scripts/evaluate.py --world-seeds 603 --out results/eval

# the paper's sealed 30-world confirmatory bank (seeds 600–629)
python scripts/make_world_bank.py --seed-base 600 --worlds 30 \
    --id-prefix final_bank-central-confirmatory --out banks/confirmatory.json
python scripts/evaluate.py --bank banks/confirmatory.json --worlds 0-29 --out results/confirmatory
```

Each episode writes a JSON row with the terminal survival (fraction of sensors alive),
alive-AUC (normalised area under the alive-fraction curve), movement and search
statistics. One world takes about 40 minutes on one CPU core (≈75 decisions × ≈30 s).
Episodes are independent, so split `--worlds` across processes to run in parallel.

On the sealed bank, the paper reports a mean survival of **0.4545** and a mean alive-AUC
of **0.8031** for LP-BTS (Linux/aarch64, torch 2.13). Evaluation is deterministic on a
fixed platform and runtime. Across platforms, floating-point differences can change
individual decisions: on ten development worlds, macOS/torch 2.8 and Linux/torch 2.13
differed by a mean of 0.0008 in survival. `tests/test_release.py` checks that the
bank regenerates to the paper's scenario hashes and physics fingerprints.

`make_world_bank.py --set key=value` changes one physics factor (e.g.
`--set consumption_rate=0.005`, `--set sensor_count=300`) for sensitivity studies.
Because the policy has no fixed output head, the same checkpoint applies unchanged.

## Train from scratch

The training scenario is seed-generated: 250 sensors with a power-law clustered
layout and a 20,000 s horizon (`lpbts/scenario.py`). The commands and seeds below match
the paper. Stages 1a and 2a dominate the cost, and their episodes are independent, so
split the seed ranges across processes.

```bash
# 1a. teacher corpus (120 episodes)
python scripts/collect_teacher_episodes.py --seeds 1000-1119 --out data/teacher
# 1b. imitation labels: executed stop + the teacher's 32-candidate set
python scripts/build_bootstrap_dataset.py --teacher data/teacher --out data/bootstrap
# 1c. bootstrap checkpoint A (listwise target, 224 sampled negatives, Adam 1e-3, 8 epochs)
python scripts/train_bootstrap.py --data data/bootstrap --out checkpoints/trained/A

# --- teacher cutoff: nothing below queries the teacher ---

# 2a. self-play with A and the frozen critic (40 episodes, B_edge = 2048)
python scripts/collect_selfplay.py --policy checkpoints/trained/A/policy_A.pt \
    --seeds 800-839 --out data/selfplay
# 2b. one teacher-free update: fit the search's own root visit distributions
python scripts/train_policy_update.py --data data/selfplay \
    --warm-start checkpoints/trained/A/policy_A.pt --out checkpoints/trained/B
```

Evaluate a trained policy with `scripts/evaluate.py --policy checkpoints/trained/B/policy_B.pt`.

**Critic.** `scripts/train_critic.py` trains V_φ on any directory of self-play episodes.
The target is terminal survival (MSE), with Adam 1e-3, batch 32, gradient clipping 5,
8 epochs, at most 60 states per episode and the best-validation checkpoint kept.
The released critic was trained this way in an earlier development generation on 79
self-play episodes from a different search operator. It was then frozen and shared,
byte for byte, by checkpoint A, the teacher-free update and every evaluation, so the
pipeline above reuses it as-is.

**Determinism.** Every stage uses fixed seeds. On a fixed platform, rerunning a stage
on the same inputs gives bit-identical outputs. Run training processes one at a time
when you need this: multithreaded float reductions in concurrent processes can
perturb the last digits.

## Frozen configuration

| | |
|---|---|
| policy checkpoint | `checkpoints/lpbts_policy.pt` (SHA-256 `0ce2ab97…`) |
| critic checkpoint | `checkpoints/lpbts_critic.pt` (SHA-256 `0153e256…`) |
| proposal draws K | 32, with replacement |
| temperature τ, smoothing ε | 1.0, 0.05 |
| search budget B_edge | 2,048 edge tokens per decision |
| c_puct | 1.5 |
| depth ceiling | 16 (never binding) |
| planner seed | 300 + decision index |
| charging radius | 30 m (taken from the world) |

Full hashes are in `checkpoints/SHA256SUMS`. They are the checkpoint identities stated
in the paper.

## Simulator

Events are processed in time order (`simulator/events.py`):

* **Sensors** drain their base consumption every 1 s heartbeat and die at zero energy.
  In the seed-generated training scenario they also pay for periodic sensing and
  for multi-hop forwarding along a minimum-spanning routing tree rooted at the base
  station (cost ∝ data × distance²). The evaluation worlds (`lpbts/worlds.py`) apply
  the base drain only. In both cases, the planning model (`simulator/mcts/`) folds
  the configured sensing and forwarding costs into each sensor's effective rate.
* **Charging** (`simulator/chargers.py`) happens at the arrival pose. All live
  sensors within radius R receive energy. The transmit power is split equally among
  them, a recipient at distance d receives λ/(d+β)² of its share (λ=36, β=30), and the
  charger dwells until the slowest recipient is full. The recipient set is decided by
  physics, never by the strategy.
* **Movement** costs a constant power while flying. Whenever the charger could not
  return to base after a move or stop, it first flies back and recharges at 50 W.

## Citation

```bibtex
@misc{tao2026lpbts,
  title  = {Learning-Guided Planning in Large Dynamic Action Spaces:
            Budgeted Tree Search for One-to-Many Mobile Charging},
  author = {Tao, Liang-Ching and Wang, Pi-Chung},
  year   = {2026},
  note   = {Preprint}
}
```

## License

MIT - see [LICENSE](LICENSE).
