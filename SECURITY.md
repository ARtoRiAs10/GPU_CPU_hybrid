# Security Policy

## Supported versions

Security fixes are applied to the latest release on `main`. Pre-1.0 releases are
supported on a best-effort basis.

## Reporting a vulnerability

Please report suspected vulnerabilities privately to the maintainer
(**ARtoRiAs10**) through GitHub's private vulnerability reporting on this
repository (Security → Report a vulnerability). Do not open a public issue.

Include:

- affected version / commit;
- a minimal reproduction or proof of concept;
- potential impact (memory disclosure, DoS, tenant escape, etc.);
- any suggested mitigation.

Do not attach real tokens, API keys, customer KV tensors, or private prompts.

## Security model and expectations

- **Tenant isolation:** blocks are namespaced by tenant; cross-tenant reads are
  rejected by the block manager.
- **Memory safety:** host buffers are pinned and zeroized before returning to
  the pool; device buffers are cleared on release of sensitive tenants when the
  feature is enabled.
- **Bounded resources:** all queues, transfer sizes, and caches are bounded;
  callers receive backpressure or explicit errors rather than unbounded
  allocation.
- **Secrets:** no credentials in the repository or logs. CI runs secret
  scanning on every push and pull request.
- **Dependencies:** Dependabot and vulnerability scanning are enabled.

See [`docs/PRODUCTION_PLAN.md`](docs/PRODUCTION_PLAN.md) for the full threat
model and production security gates.
