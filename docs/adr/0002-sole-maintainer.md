# ADR 0002: Single-maintainer governance

- **Status:** accepted
- **Date:** 2026-12-19
- **Deciders:** ARtoRiAs10

## Context

The repository is owned by `ARtoRiAs10` and must remain unambiguous in
provenance. The project needs automation and documentation to mitigate
single-maintainer risk.

## Decision

- `ARtoRiAs10` is the only contributor and CODEOWNER.
- No other collaborators, write-capable bots, or co-authors are added.
- External issues and design discussions are welcome; external code
  contributions are not merged.
- Bus-factor risk is mitigated with ADRs, runbooks, reproducible builds, and CI.

## Consequences

- All commits must be authored as `ARtoRiAs10`; branch protection enforces
  owner review.
- Community code contributions are intentionally not accepted in v1; this may
  be revisited in a future ADR.
