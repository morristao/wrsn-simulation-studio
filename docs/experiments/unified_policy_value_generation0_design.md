# Unified policy-value Generation 0 design

## Scope

Generation 0 introduces one shared sensor–charger GNN representation with a
candidate-conditioned policy head and a state-value head. It is opt-in research
code. It does not replace the released LP-BTS policy, critic, search, checkpoints,
or exact simulator.

## Why functional distillation is required

The released `ProposalPolicy` and `ValueCritic` instantiate separate encoders even
though their encoder classes have the same architecture. Their heads therefore
consume different learned representation spaces. Copying both old heads onto one
arbitrarily selected encoder would not preserve both functions.

Generation 0 uses two-teacher functional distillation:

```text
released ProposalPolicy -> distribution over the same S1 candidates --+
                                                                    +--> unified student
released ValueCritic ----> value on the same state ------------------+
```

The shared trunk and policy branch are initialized from the released policy, which
preserves the policy function exactly before training. The new value head remains
independently initialized. Policy KL and value regression then jointly update the
shared trunk and their respective heads. An optional, bounded terminal-outcome
mixture prevents the student value from being limited entirely to teacher errors.
It is disabled by default for the pure fidelity stage and must be recorded when used.

This is warm-start preservation, not evidence that the unified model is improved.
Held-out policy fidelity and value fidelity must be reported before joint self-play.

## Lazy cached inference

At a newly reached MCTS leaf:

```text
cache = unified.encode(state_features)
value = unified.value_from_cache(cache)
```

If and only if the leaf is revisited for expansion:

```text
S1_candidates = build_S1(state)
candidate_features = build_candidate_features(state, S1_candidates)
prior = unified.policy_logits_from_cache(cache, candidate_features)
```

Candidate-only feature construction deliberately omits the sensor kNN graph, so the
shared GNN is not rerun. This preserves AlphaZero's shared representation while
respecting the fact that WRSN candidate construction is much more expensive than
enumerating legal board moves.

## Generation 0 gates

Before any runtime comparison, a newly distilled checkpoint should report on seeds
held out at the episode level:

- policy KL to the released teacher over the full S1 support;
- policy top-1 agreement and teacher mass retained in student top-10;
- value MAE to the released critic and to terminal outcomes;
- exact teacher checkpoint hashes, data split, source identity and checkpoint hash.

Passing fidelity gates permits joint-improvement experiments; it does not promote
the checkpoint. Later generations replace teacher imitation with search-policy
targets and real episode outcomes while updating the shared trunk and both heads in
one optimization process.

## Deferred work

Learned dynamics is not part of Generation 0. Search continues to use the exact
event-driven simulator. A MuZero-style latent dynamics model may be considered only
after unified policy-value search is validated and multi-step model drift, energy
conservation, death events and charging semantics have explicit tests.
