# S1 fixed-simulation search-support comparison

## Question

With the deterministic S1 full-coverage backbone fixed, does exposing every S1
candidate to PUCT improve search over the released LP-BTS sampled-32 support under
the same AlphaZero-style completed-simulation budget?

This is a single-charger development experiment. It is not multi-charger evidence,
checkpoint promotion, retraining, or a claim that 800 simulations is optimal.

## Frozen factors

- S1 greedy discrete disk/set-cover selector at every newly expanded state.
- Released policy and critic checkpoints, unchanged.
- PUCT `c_puct=1.5`, most-visited root commitment, maximum depth 16.
- Released transition physics, candidate construction, and simulator.
- Exactly 800 completed root-to-leaf simulations per decision in the first pilot.
- The policy is normalized over the S1 candidate support at each expanded state.

## Compared arms

1. `sampled32`: released tempered, epsilon-smoothed, with-replacement 32-draw
   proposal and sampling-corrected prior, applied after S1.
2. `all_open`: every S1 candidate is a PUCT edge; its normalized policy probability
   is the edge prior. No candidate sampling is performed.

The only intended arm difference is search support construction. Both arms use the
same completed-simulation stopping rule.

## Budget accounting

One completed simulation starts at the root, follows cached PUCT edges until a new
child (or a terminal/depth-limited leaf) is reached, obtains the leaf value, and
backs that value up. A deeper path still counts as one simulation. The following
are recorded separately and do not stop the search:

- traversed edge count, including cached edges;
- real transition-model calls;
- policy calls, critic calls, and expanded nodes;
- completed-leaf depth histogram and wall time.

This matches AlphaZero's simulation-count abstraction more closely than the released
LP-BTS edge-token stop. It does not make deep simulations computationally free; their
extra edge traversals remain visible in cost and latency metrics.

## Interpretation order

First verify exact budget equality, S1 full coverage, checkpoint identity, no
fallback, and the intended support difference. Then compare root coverage/touch
rates, visit concentration, depth, transition and network costs, latency, survival,
alive-AUC, and movement. A later budget curve may compare 128, 256, 512, 800, 1024,
and 2048 simulations, but it is not part of the initial isolated implementation.
