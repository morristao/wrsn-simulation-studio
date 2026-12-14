# Unified policy-value bounded development protocol

## Question

Can one shared state encoder with candidate-conditioned policy and scalar value
heads run S1 full-coverage MCTS, survive a two-teacher Generation-0 distillation,
and complete one joint policy/value update without changing simulator physics?

This is a development experiment.  It is not a confirmatory benchmark, checkpoint
promotion, final architecture acceptance, or evidence for multiple chargers.

## Frozen components

- Exact event-driven simulator and physical model.
- S1 full-coverage candidate selector.
- Fixed completed-simulation accounting.
- Released `lpbts_policy.pt` and `lpbts_critic.pt` as read-only Gen0 teachers.
- One shared `_Encoder`; candidate policy and scalar value are separate heads.
- Exact simulator transitions; no learned dynamics model.

## Stages

1. Collect eight independent teacher-state episodes (seeds 9400--9407).
2. Initialize the unified policy branch exactly from the released policy and
   functionally distil policy and value teachers.  Split by episode seed.
3. Collect six unified all-open S1 self-play episodes (seeds 9500--9505).
4. Apply one joint update: root visit cross-entropy plus terminal-survival MSE,
   with both losses updating the shared encoder.
5. On three unseen sealed worlds (seeds 9600--9602), compare equal-budget arms:
   old sampled-32, old all-open, Gen0 all-open, and Gen1 all-open.

The development budget is 256 completed simulations per decision.  The data
collection horizon is 6,000 seconds and the unseen-world evaluation horizon is
12,000 seconds.  All runs must report fallback counts, depth, root actions
touched, decision time, survival, alive AUC, and movement.

## Reproducibility and interpretation

The remote execution uses a content-hashed source archive in a new directory.
The runner records source HEAD, archive SHA256, teacher checkpoint SHA256 values,
input episode hashes, generated checkpoint hashes, and a complete result manifest.
Large episodes and checkpoints remain outside Git; the compact retrieved summary
and artifact identities are tracked after verification.

Three evaluation seeds are sufficient to detect integration failures and obtain
an initial paired effect direction.  They are not sufficient for a paper claim or
statistical superiority.  A negative Gen1 result does not reject the architecture:
it can reflect the small self-play set, one update generation, or the bounded
search budget.  No generated checkpoint becomes canonical without a separate,
larger confirmation and explicit promotion decision.
