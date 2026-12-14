# LP-BTS S1/S2/S3 coverage-selector development pilot

Status: **complete development pilot; no method promotion**

Protocol: `docs/experiments/coverage_selector_s123_protocol.md`

Compact evidence: `docs/experiments/coverage_selector_s123_pilot_summary.json`

Raw local evidence: `results/coverage_selector_s123_v1_episode/` (Git-ignored)

## Scope and fairness

This experiment changed only the candidate universe supplied to released
LP-BTS. The frozen policy and critic, node-local `K=32` sampling with
replacement, sampling-corrected prior, `c_puct=1.5`, most-visited root
commitment, transition physics and `B_edge=2048` accounting were common.

All three arms used development world seed 700, scenario SHA-256
`7ca79238c3efb33b1fc3d6ab04d3be40632f67ad2a8ab46d497097e2800e3fa1`.
The sealed confirmatory bank was not used. All 3/3 episodes completed with zero
fallbacks, identical checkpoint hashes and the same 30,000-second horizon.

Before selection, every arm collapsed an exact live-recipient signature to one
deterministic representative. S1 then performed full greedy set cover; S2 used
urgency-weighted maximum coverage with cap 32; S3 used saturated submodular
coverage with cap 32 and `eta=0.15`.

## Results

| metric | S1 set cover | S2 weighted max coverage | S3 saturated submodular |
|---|---:|---:|---:|
| final survival | **0.492** | 0.460 | 0.476 |
| alive-AUC | 0.79815 | 0.79102 | **0.79859** |
| decisions | **104** | 122 | 111 |
| total wall time (s) | 2141.80 | 2132.51 | **1983.96** |
| mean decision time (s) | 20.58 | **17.47** | 17.86 |
| mean retained root actions | 113.13 | **32.00** | **32.00** |
| mean sensor coverage | **1.000** | 0.420 | 0.396 |
| mean urgency-weighted coverage | **1.000** | 0.726 | 0.704 |
| mean evaluated-leaf depth | 2.698 | 3.013 | **3.119** |

The selector itself was not the latency bottleneck: mean root collapse plus
selection cost was 16.5 ms for S1, 11.4 ms for S2 and 14.0 ms for S3. The
released 2,048-edge search dominated every decision.

Relative to S1, S3 retained 71.7% fewer root actions, reduced mean decision
time by 13.2% and total episode time by 7.4%, and increased mean search depth
by 15.6%. Its alive-AUC was higher by only 0.00044, while final survival was
lower by 0.016, equal to four of 250 sensors.

S2 had the fastest individual decision, but required the most decisions and
had the lowest survival and alive-AUC. On this seed S3 exceeded S2 by 0.016
survival and 0.00757 alive-AUC and completed the episode 7.0% faster, despite
S2 retaining slightly more urgency-weighted coverage.

## Interpretation

S1 demonstrates that fixed-radius full coverage is not equivalent to a small
search support in this sparse world: after reducing about 1,200 physical stops
to roughly 470 unique coverage signatures, it still needed an average of 113
actions to cover every live sensor. It preserves breadth and had the best final
survival on this seed, but it does not meet the intended approximately-32-way
compression target.

S2 shows that maximizing only first-coverage urgency can be too narrow. Its
high weighted coverage did not translate into better closed-loop outcome on
this seed.

S3 currently provides the best compression-first trade-off: fixed 32-action
support, lowest total episode time, deepest search and alive-AUC effectively
tied with S1 in this pilot. It did not match S1's final survival, so this is a
reason to advance S3 to paired multi-seed testing with S1 as the full-coverage
control, not a reason to declare S3 superior.

The present recommendation is therefore:

1. advance S3 as the provisional compressed selector;
2. retain S1 as the breadth/full-coverage control;
3. do not advance S2 unless later evidence identifies a specific failure in
   the current inverse-TTD weighting rather than the objective itself;
4. keep the released LP-BTS allocator unchanged until the selector comparison
   is resolved across multiple unseen development seeds.

This one-seed pilot is not statistical superiority, checkpoint promotion,
final architecture acceptance, value-head qualification or multi-charger
evidence.

## Execution note

All three scientific rows were atomically complete before a compact-summary
type error occurred: `alive_auc_from_logger` returns an `alive_auc_v1` object,
while the summarizer initially expected a scalar. The raw rows already held
the correct structured values and were not rerun or modified. Postprocessing
was repaired to extract only the nested scalar at the summary boundary; the
full test suite then passed 24/24.

Artifact identities are recorded in the compact summary. The executed
manifest SHA-256 is
`3d2da10d1bd974c92f7fd58bc439d31547510c47c53f85dc903cdbb151f5b038`.
