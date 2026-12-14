# S1 fixed-simulation search-support pilot

## Result

The fixed-simulation implementation passed its accounting and fairness checks, but
the single development episode does **not** support replacing sampled-32 with
all-open PUCT at 800 simulations. All-open exposed substantially more of the S1
support, while spreading the same simulation budget across a wider root and reaching
shallower leaves on average.

This is a diagnostic single-seed result, not a statistical comparison. It does not
qualify Sequential Halving, retrain either network, replace the released LP-BTS
search, or provide multi-charger evidence.

## Frozen comparison

Both arms used development seed 700, the same 30,000 s world, S1 at every expanded
state, the released policy and critic, PUCT `c_puct=1.5`, maximum depth 16, and
most-visited root commitment. Every decision completed exactly 800 root-to-leaf
simulations. Traversed edges were recorded as cost rather than used as a stopping
condition.

The sole intended arm difference was support construction:

- `sampled32`: the released 32 with-replacement draws and sampling-corrected prior
  after S1;
- `all_open`: every S1 candidate was a PUCT edge with its normalized policy prior.

The scenario, checkpoint identities and first-root state hashes match. Across both
runs there were no fallbacks, no decisions with a simulation count other than 800,
no incomplete S1 coverage, and no prior-normalization failure.

## Measurements

| Metric | S1 + sampled-32 | S1 + all-open | all-open minus sampled-32 |
|---|---:|---:|---:|
| Survival | 0.488 (122/250) | 0.480 (120/250) | -0.008 (-2 sensors) |
| Alive-AUC | 0.798889 | 0.797264 | -0.001625 |
| Movement | 65,147.13 | 86,834.93 | +33.29% |
| Decisions | 102 | 144 | +42 |
| Mean decision time | 20.723 s | 19.545 s | -5.68% |
| Episode wall time | 2,114.91 s | 2,815.65 s | +33.13% |
| Mean S1 candidates | 113.73 | 113.09 | descriptive; trajectories diverged |
| Mean root search edges | 20.47 | 113.09 | +92.62 |
| Mean root actions touched | 20.35 | 68.98 | 3.39× |
| Completed simulations/decision | 800 | 800 | 0 |
| Mean edge traversals/decision | 2,184.50 | 1,939.90 | -11.20% |
| Mean transition calls/decision | 793.69 | 794.10 | +0.41 |
| Mean leaf depth | 2.731 | 2.425 | -11.20% |
| Mean maximum depth | 5.265 | 4.771 | -0.494 |

The initial state illustrates the mechanism without trajectory confounding. S1
retained 122 actions from 1,330 physical candidates and covered all 250 sensors.
Sampled-32 produced only 17 unique root edges and touched all 17; all-open exposed
122 edges and touched 76. With the same 800 simulations, their mean leaf depths were
2.846 and 2.503 respectively. They selected different first actions, after which the
episode trajectories were no longer paired state by state.

## Interpretation

The experiment successfully removes the old depth penalty from the stopping rule:
deep paths consume additional edge traversals and wall time, but they do not reduce
the exact number of completed simulations. This accounting should remain the common
budget definition for subsequent allocator studies.

However, full support alone is not enough. At 800 simulations, standard PUCT touched
about 69 of 113 all-open root actions per decision, compared with about 20 under the
sampled arm. That wider exploration reduced depth and, in this seed, led to more
decisions, movement and base recharges without improving survival or AUC. The result
is consistent with simulation dilution; it does not prove that all-open is generally
inferior, because there is only one development seed and the trajectories diverge
after the first action.

A later allocator experiment can use this implementation as the accounting baseline.
The scientifically relevant next comparison would keep S1 and the fixed-simulation
contract, then isolate a root budget allocator such as Sequential Halving rather than
changing policy, critic and allocator together. No such follow-up was run here.

## Reproducibility and artifacts

Command:

```bash
.venv/bin/python scripts/run_s1_fixed_simulation_comparison.py \
  --mode episode --seeds 700 --simulation-budget 800 --workers 2 \
  --out results/s1_fixed_simulation_comparison_v1_episode
```

The output directory is gitignored. Its small tracked identity record is
[`s1_fixed_simulation_pilot_summary.json`](s1_fixed_simulation_pilot_summary.json).
The raw artifact hashes are:

- manifest: `7477e6d0c1a9252eb60bfc39ba599f201c2894428cf1501b9fdea048c7a07c03`;
- raw summary: `71ac426775441d148f7b7b49afa57d77744dbf61581563fd5095143285a42671`;
- sampled-32 run: `a36baa83b4ad782cf524c540ed5c20a88362c5a3eb93bbbcbde14e77f65cb53d`;
- all-open run: `d56320d8857fb6d9bc6982b7ba1d83a90cecf6ce7da50c6f3e55296f68d63dd9`.

The manifest binds the exact source-file hashes and the combined implementation
identity `8d365cc2d5beadcde3df41c8e16e72aa130d16229609877f917a3d6be3cb2ab4`.
