# Unified policy-value phase 1: corrected self-play loop

## Purpose

Phase 1 corrects three limitations found in the first unified development run:
deterministic self-play action execution, nearly constant terminal-survival
value labels, and no durable replay record.  It does not change the exact
simulator, S1 full-coverage action support, fixed completed-simulation budget,
or the deterministic evaluation protocol.

## Root exploration

At a self-play root with network prior \(P\), draw a symmetric Dirichlet vector
\(\eta\) and use the PUCT-only prior

\[
P' = (1-\epsilon) P + \epsilon \eta.
\]

This occurs only at the root of a self-play decision.  The stored neural prior
is unchanged; evaluation uses \(\epsilon=0\).  The implementation specifies a
total Dirichlet concentration and divides it by the current S1 candidate count,
so that a state with 80 actions and one with 125 actions receive comparable
overall perturbation.  The default is \(\epsilon=0.25\), total concentration
10.0, and must be regarded as a development setting, not a frozen optimum.

For early self-play decisions, the committed action is sampled from
\(N(a)^{1/\tau}\), where \(N\) is the root visit count and \(\tau=1\) by
default.  Later actions use deterministic most-visit selection.  This mirrors
the role of AlphaZero root noise and visit-temperature while preserving an
unnoised deterministic evaluation path.  This is adapted from the original
AlphaZero self-play formulation, not copied hyperparameter-for-hyperparameter:
[Silver et al., 2018](https://doi.org/10.1126/science.aar6404).

## Value target

For a decision at time \(t\), the new label is

\[
G_t = \frac{1}{T}\int_t^T \frac{\text{live sensors}(u)}{\text{initial sensors}}du.
\]

The heartbeat trace supplies the integral after the exact episode finishes.
The denominator remains the full episode horizon \(T\), rather than the
remaining horizon \(T-t\): spending time is therefore visible to the value
function.  \(G_0\) equals the usual Alive-AUC.  The old terminal-survival
field remains as provenance but is no longer copied as the value label for all
states.

## Replay

Every self-play artifact is immutable and content-hashed.  The catalog script
records paths, bytes, SHA256, seed, trace count and target availability without
copying raw trajectories.  Later joint updates may replay old MCTS policy
targets.  Old Generation-0 artifacts lack future-AUC labels, so they are safely
treated as policy-only replay; newly collected phase-1 artifacts train both
policy and value.

Validation and test data are always current-generation seed partitions.  Replay
records enter only the training partition, avoiding leakage into model
selection.

This bounded recent-trajectory replay design follows the general pattern used
by AlphaZero-family systems and MuZero; it is not a claim that their game-scale
buffer sizes transfer directly to WRSN.  See
[Schrittwieser et al., 2020](https://www.nature.com/articles/s41586-020-03051-4).

## Gates before multi-generation training

- Verify every self-play trace has root-noise and action-temperature provenance.
- Verify every new trace has a finite future-AUC target in \([0,1]\).
- Report target variance, root visit entropy, actual `N > 0` root edges, action
  repetition, simulator-time advance, fallback count and decision wall time.
- Select the checkpoint by held-out current-generation criteria, never merely
  the final epoch.
- Compare every generation against the frozen sampled-32 and all-open baselines
  on distinct development seeds.

This remains development evidence.  It is not a checkpoint promotion,
multi-charger result, statistical-superiority claim, or final architecture
acceptance.
