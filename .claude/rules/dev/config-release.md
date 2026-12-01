---
paths:
  - "**/.env*"
  - "**/{Dockerfile,Containerfile}*"
  - "**/*compose*.{yml,yaml}"
  - "**/{Makefile,Taskfile.yml,Justfile,Procfile}"
  - "**/.github/**"
  - "**/.gitlab-ci.yml"
  - "**/{config,configs,deploy,deployments,helm,charts,k8s,kubernetes,infra,terraform,ops}/**"
  - "**/*.{tf,tfvars}"
  - "**/{settings,config,application,appsettings}*.{yml,yaml,json,toml,ini,properties}"
  - "**/CHANGELOG*"
  - "**/*{flag,Flag,feature,Feature}*"
---
# Configuration & Release Rules

## Configuration
- Config comes from the environment (env vars, mounted files, a config service), never hard-coded per environment. The same build artifact runs in every environment.
- Load and **validate all config at startup** (types, required keys, ranges). Fail fast with a clear message naming the missing or invalid key, never printing its value.
- Keep a documented `.env.example` (or a config schema) with every key, its default and a description, and placeholders for secrets.
- Secrets come from a secret manager or CI secrets only (see `workflow/safety.md`).
- Defaults are safe: debug off, verbose errors off, strict CORS, TLS verification on.

## Feature flags
- Ship risky or incomplete features behind a flag, default off.
- Every flag has an owner, a ticket and a removal date. Remove the flag and its dead branch within 1-2 releases after full rollout.
- Test both flag states. Never nest flags more than one level deep.

## Backward-compatible releases
- Assume old and new versions run at the same time (rolling deploys, multiple clients). Every change must be compatible with N-1:
  - DB: expand → migrate → contract (see `dev/database.md`). Migrations run **before** the code that needs them.
  - APIs and events: additive only (see `dev/api-design.md`).
  - Config: add new keys with defaults before code reads them, and remove old keys only after the code stops reading them.
- Never couple a schema removal and a code change in the same deploy.

## Release process
- Every release has a version (SemVer for libraries and APIs), a changelog entry (Added / Changed / Fixed / Removed / Security), and a tag.
- Build once and promote the same artifact through environments. No rebuilding per environment.
- CI gates before merge: build, lint, tests, dependency/security audit. A red main branch blocks all merges until fixed or reverted.

## Rollout & rollback
- Gradual rollout for risky changes (canary or percentage flag), with metrics watched against the success criteria.
- Every release has a **rollback plan** written before deploy: the revert command, the previous artifact, the flag to disable, and the data implications.
- Prefer roll-forward fixes only when a rollback is impossible (e.g. after a contract migration). Know which situation you're in before deploying.
- After deploy: verify health checks, error rate and latency against the baseline, then close the ticket.

## Environments
- Dev and test never touch production data or credentials. Production access is audited and time-bound.
