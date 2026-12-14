# LP-BTS S1/S2/S3 candidate-selector pilot protocol

Status: development protocol; not confirmatory evidence.

## Question

With the released single-charger LP-BTS otherwise unchanged, how do three
deterministic coverage selectors compare in candidate count, coverage, selector
cost, total decision time, search depth and development-world outcome?

## Frozen common path

- Upstream LP-BTS policy and critic checkpoints are loaded byte-for-byte.
- Full stop proposals remain atomic, midpoint, equal-radius intersection and
  local triple minimum-enclosing-circle centres.
- Every exact live-recipient signature keeps one representative using the same
  deterministic key: arrival survivors, travel plus estimated dwell, minimum
  recipient charging rate, travel distance and canonical action ID.
- Node-local proposal sampling remains `K=32`, with replacement, with the
  released sampling-corrected prior.
- PUCT remains `c_puct=1.5`; root commitment remains most visits with child-Q
  tie-break; the critic, transitions, charging physics and edge accounting are
  unchanged.
- The pilot uses `B_edge=2048`. Sequential halving, progressive widening,
  root-pool reuse and training are prohibited.

## Arms

- `S1`: greedy discrete fixed-radius disk/set cover. Repeatedly retain the stop
  covering the most currently uncovered live sensors until all are covered.
  The output width is variable and is not capped at 32.
- `S2`: greedy urgency-weighted maximum coverage, at most 32 stops. Sensor
  urgency is inverse time-to-death with a 60-second floor and mean-one
  normalization over live sensors.
- `S3`: greedy monotone submodular saturated coverage, at most 32 stops. A
  sensor's next coverage contribution is multiplied by `eta^m`, where `m` is
  its current membership count and `eta=0.15`.

The three arms differ only in selector objective after the common
coverage-signature representative collapse.

## Execution stages

1. Unit and integration tests at a reduced test-only edge budget.
2. Same-world first-decision pilot at the released `B_edge=2048`.
3. If stages 1--2 are valid, one complete paired development world, seed 700,
   horizon 30,000 seconds, again at `B_edge=2048`.

Seed 700 is not part of the sealed confirmatory bank 600--629. No confirmatory
world may be consumed by this pilot.

## Required output

For every arm record checkpoint hashes, scenario hash, full/unique/retained
candidate counts, coverage and weighted coverage, membership multiplicity,
selector time, total decision time, edge tokens, simulations, mean/max search
depth, fallbacks, survival and alive-AUC when a full episode completes.

## Interpretation boundary

A one-seed episode can reveal implementation failures, extreme action-space
effects and a development-world direction. It cannot select a scientifically
superior method, establish statistical superiority, promote a checkpoint,
authorize a search-allocator change or support a multi-charger claim. A later
multi-seed contract is required before choosing one selector as the new method.
