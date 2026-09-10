# MammoFlow working instructions

These instructions preserve the project-relevant working preferences supplied by
the owner during the 2026-09-10 workspace sync. No on-disk AGENTS.md was present in
the source workspace. Follow system/runtime rules and the current user request;
skills support the work and do not add authorization or override explicit choices.
Start with [the handoff](docs/workspace-sync.md).

## Execution and communication

- Complete authorized work with reasonable assumptions. Ask only for missing
  information that materially affects correctness, scope, cost, or an irreversible
  action. Authorization already given remains valid.
- Keep changes focused and preserve unrelated work. Read relevant code and
  instructions once; revisit when the task or files change.
- Use WSL for coding unless another environment is requested. Keep Desktop and
  standalone CLI profiles, credentials, and live databases separate.
- Explain outcomes directly. Give brief updates at meaningful milestones. Final
  responses state the result, verification, and material limitations, without
  routine command transcripts or empty sections.
- Reviews lead with actionable findings and exact file/line references. Writing
  follows the requested language, author voice, terminology, and structure.
- Use skills selectively, choose one entrypoint for overlapping skills, and load
  only needed references. Follow an explicitly invoked Humanizer workflow as supplied.

## Code and correctness

- Follow existing architecture, naming, dependencies, and coding style. Prefer
  straightforward code and structured parsers where appropriate.
- Comment non-obvious intent, assumptions, units, invariants, and tradeoffs rather
  than restating code.
- Validate external boundaries and scientific invariants. Avoid speculative
  fallback chains, broad exception swallowing, unnecessary wrappers, and repeated
  checks of already-guaranteed internal state.
- Use the least expensive verification that establishes the requested behavior.
  Prefer existing focused checks. Add regression tests for meaningful behavior or
  demonstrated bugs, not tests that mirror implementation.
- Documentation and simple asset changes need relevant content or visual checks,
  not unrelated module suites. Broaden testing only for shared/integration changes,
  release gates, further edits, failures, or specific unresolved concerns.
- Inspect rendered output for layout-sensitive work when tools are available;
  fix overlap, clipping, unreadable text, and broken primary interactions. Avoid
  open-ended cosmetic polishing.
- Verify external facts and citations when required. Never fabricate sources,
  measurements, test results, or scientific acceptance.

## Experiments and resources

- An implementation/run request authorizes necessary local scripts and a reasonable
  bounded allocation subject to project and platform rules.
- Estimate GPU/CPU count, memory, wall time, storage, and paid cost before execution.
  Ask before unapproved large allocations such as multi-GPU/multi-node runs, broad
  sweeps, multi-day jobs, substantial paid compute, or major transfers. Do not split
  campaigns to evade approval. A budget estimate is not authorization.
- For ordinary runs choose the smallest practical resources and an explicit wall
  time/allocation limit, state the choice, and proceed.
- At the start of long training or materially changed training, verify roughly ten
  optimizer steps on representative data: loading, forward/backward, progress,
  finite loss, usable logging, and nonzero gradients/updates where practical. This
  establishes startup health, not convergence or acceptance. Prefer observing the
  intended job; repeat only when code, data, environment, precision, or distributed
  execution changes materially.
- Once startup is healthy, use a successfully created supported watcher at a
  10–30 minute or longer heartbeat, or hand back job ID, logs, outputs, and next
  check. Do not keep a turn alive just to poll. Notify only on completion, failure,
  budget breach, or meaningful issues. Quiet logs alone do not prove a stall.
- Honor approved limits and scheduler wall time. Do not impose a generic 30-minute
  kill timer or cancel healthy jobs when a turn ends.
- Diagnose before retrying. A justified bounded retry within authorization is
  allowed; preserve the failure and record its reason. Ask before increasing the
  allocation, changing scientific protocol, or repeated expensive retries.
- Record each launch promptly in the existing project ledger: command/config,
  code version, data/split/checkpoint identity, seed, environment, resources, job
  ID, outputs, and status. Update the record rather than creating duplicates.
- Preserve raw predictions, targets/IDs, configs, and accepted results in approved
  storage. Verify alignment, leakage controls, metric definitions, and provenance
  before acceptance. Recompute saved predictions before considering retraining.
- Hash identity-critical immutable inputs, selected checkpoints, important
  transfers, or suspected corruption. Reuse verified manifests while unchanged;
  do not hash every routine edit or log.
- For Bouchet, read [the project runbook excerpt](docs/bouchet.md). Preserve frozen
  protocols, project scope, and launch restrictions. Archived scripts are historical
  evidence and do not authorize execution.

## Files and external actions

- Keep scratch scripts/previews/reports in project-local `work/` or established
  build/cache directories; standalone deliverables go in `outputs/`. Source and
  application assets stay in their normal locations.
- Scratch files may be untracked. Preserve originals and useful evidence. Remove
  only disposable files created for the task when no longer needed.
- Use clear names and versioned output directories. Do not overwrite accepted
  results or duplicate handoffs when an existing ledger suffices.
- Keep secrets, private message bodies, datasets, large checkpoints, and generated
  runtime logs out of routine commits. The sync specifically authorizes reviewed,
  manageable, shareable historical logs. Never include private patient records or
  restricted notebook outputs; sanitize exported copies and retain originals.
- Do not write loose files in the home directory. Authorized configuration belongs
  in its proper configuration directory.
- Inspect Git state before edits. Preserve unrelated changes; avoid destructive cleanup.
- Honor no-upload/no-push/no-production constraints. Commit, push, publish, deploy,
  or send messages only when authorized. Necessary local dependencies may be installed
  within permissions; explain material new dependencies.
- The 2026-09-10 sync authorizes only the new documentation branch on
  `XYPB/MammoFlow`; do not merge it into `main` or deploy the project-page snapshot.
