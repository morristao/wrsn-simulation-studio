# Project scope

WRSN Simulation Studio is a visual simulation system derived from LP-BTS.
The release branch contains the application runtime; research/multi-charger preserves experiments and history.
The inherited runtime currently implements the single-charger release only.
Read README.md and docs/LP_BTS_UPSTREAM_README.md before changing behavior.

## Preservation

- Preserve the single-charger reference and upstream provenance.
- Do not overwrite frozen checkpoints or change scientific claims without evidence.
- Keep new generated data, results and environments out of Git; retain small contracts, summaries and artifact hashes.
- Changes in this repository do not authorize edits in sibling historical repositories.
- Do not push or delete external or historical data without explicit authorization.

## Development

- Inspect current code and relevant tests before implementation.
- Explicitly define shared-time and overlapping-charge semantics before implementing multi-charger behavior.
- Validate single-charger compatibility and energy accounting when changing simulation physics.
- Document accepted findings and scoped negative results, including seeds, configuration and source commit.
- Use Traditional Chinese for user-facing reports by default.
