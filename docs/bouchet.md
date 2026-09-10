# Bouchet (Yale YCRC) runbook — project excerpt

Exported 2026-09-10 from `/mnt/c/Users/duyx2/Documents/Codex/docs/bouchet.md`. Unrelated project storage examples were omitted. Partition/account examples are historical; verify them before a new job. This file contains no SSH configuration, keys, or authentication state.

Bouchet is the remote execution environment for GPU training, inference, and large
evaluation jobs. Keep orchestration, source changes, and provenance records in the
local project; use Bouchet for scheduled compute. Do not run GPU workloads on a
login node, and do not treat a Slurm `COMPLETED` state as scientific acceptance.
Cluster inventory, quotas, partitions, and authentication policy can change, so
verify current values when selecting a new project, account, partition, or resource class. Reuse this discovery within an unchanged session.

## Resource decisions and startup checks

Apply the global resource policy: ask before unspecified large allocations; otherwise state and use a reasonable bounded allocation. A runbook example does not authorize a sweep or paid compute.

For a long training job, observe roughly 10 successful optimizer steps before leaving it unattended. Confirm representative data loading, forward/backward passes, optimizer progress, finite loss, and logging. Reuse this startup evidence for unchanged training paths.

After startup, use scheduler-aware monitoring with a 10-30 minute heartbeat (longer when appropriate), or hand back the exact job ID and log/output paths. Only announce an active watcher after its creation succeeds. Stay quiet on unchanged healthy state; notify on completion, failure, budget breach, or required action. Scheduler wall time is the execution limit; no generic interactive timeout should kill a healthy job.

### Access and SSH

- Prefer the configured alias `ssh bouchet` (user `yd344`, host
  `bouchet.ycrc.yale.edu`) rather than duplicating connection details in scripts.
- The local alias uses `ControlMaster auto`, a per-connection control path,
  `ControlPersist 8h`, and keepalives. Check whether the master is still usable
  with `ssh -O check bouchet`; a running master reduces repeat handshakes but does
  not extend Duo validity.
- If authentication expires, connect interactively and complete the Duo prompt;
  never put a passcode, token, or approval detail in a script, log, or repository.
  `ssh -o BatchMode=yes bouchet 'command'` is suitable for read-only polling when
  the authenticated master is alive.
- Use a project-specific remote working tree and synchronize source with Git.
  Avoid making uncommitted, long-lived code edits only on the cluster.

### Storage roles and transfer

MammoFlow historical scripts refer to `~/project/mammo_sd`, its `data/`, `runs/`, and `logs/` directories. These are references, not verified current storage locations. Confirm paths and access on Bouchet before transferring anything.

Before moving a large artifact, resolve its exact path and inspect size and available space. Transfer only the required, versioned artifact (for example with `rsync -avP`). Record the source path, size, and code/configuration identity. For selected checkpoints, frozen inputs, important transfers, or suspected corruption, compute or reuse a trusted checksum and verify it at the destination; do not rehash unchanged artifacts or routine logs. Never bulk-copy checkpoints, datasets, W&B directories,
or logs; never overwrite an existing result. Use `df -h` (and `quota` when
available) on the relevant mount before launching a large job.

### Partitions and GPU requests

Partition names and availability are live state. Start with:

```bash
sinfo -o "%P|%a|%l|%G|%D|%C"
sinfo -N -o "%P|%N|%T|%G|%m|%c|%f" | head
```

Observed Bouchet partitions and their intended use are:

- `gpu_rtx6000` (also exposed through the `gpu` family) for regular RTX Pro
  6000 Blackwell jobs. Request the named GRES when hardware matters, e.g.
  `--partition=gpu_rtx6000 --gpus=rtx_pro_6000_blackwell:1`.
- `gpu_devel` for bounded interactive/development smoke tests. Use `salloc` or
  a short `sbatch` job with an explicit time limit and the exact GPU type.
- `gpu_h200` and `gpu_b200` for dedicated H200/B200 resources when the project
  is authorized for them. `priority_gpu` is a higher-tier partition whose live
  configuration restricts access to the `priority` account; do not assume a
  normal PI account can submit there.
- `scavenge_gpu` is lower priority and configured for requeue/preemption. Use it
  only for checkpointable or restart-safe work, and expect interruption.
- CPU-only `day`, `week`, and `priority` partitions are useful for preprocessing
  or aggregation when a GPU is unnecessary. Do not request a GPU for CPU work.

Use explicit `--time`, `--nodes=1`, `--ntasks=1`, `--cpus-per-task`, `--mem`, and
`--gpus`/`--gres` values. Avoid bare `--gpus=1` when the GPU generation affects
the result. The partition's default time is short even when its maximum is large;
set the real wall time in every script. Limit arrays with `%N` (for example,
`--array=0-5%3`) so one user does not consume all available GPUs. Pending reasons
such as `Resources`, `Priority`, `JobArrayTaskLimit`, or `Dependency` describe
scheduling state, not a failed computation.

### Environment and submission

Initialize the environment inside the batch script rather than relying on the
login shell. The established project pattern is `module load miniconda` followed
by `conda activate b200_env`; some jobs need to source the site `conda.sh` first.
Record `python`, PyTorch/CUDA versions, visible GPUs, environment name, and the
code commit in the job's provenance. Set `WANDB_MODE=offline` and
`TOKENIZERS_PARALLELISM=false` when appropriate, and do not upload private data or
manuscripts.

Submit and inspect jobs with:

```bash
JOBID=$(sbatch --parsable path/to/job.sbatch)
squeue -u "$USER" -o "%.18i|%.12T|%.12M|%.12l|%.80R|%.30j"
scontrol show job "$JOBID"
sacct -X -j "$JOBID" --parsable2 --noheader \
  -o JobIDRaw,State,ExitCode,Elapsed,Start,End,Reason,JobName
```

For arrays, inspect every child element rather than relying on the aggregate
array state. Check the output root, expected files, completion markers when the workflow uses them, and raw predictions after Slurm finishes. Checksum only identity-critical artifacts under the global checksum policy. A clean exit code is necessary
but not sufficient: acceptance also requires the exact split/labels, no grouped
data leakage, checkpoint identity and loading coverage, configuration and code
SHA, independent metric reproduction, and selection only on validation data.

### Dependent jobs

Use scheduler dependencies when the parent is still known to Slurm:

```bash
PARENT=$(sbatch --parsable train.sbatch)
CHILD=$(sbatch --parsable --dependency=afterok:"$PARENT" eval.sbatch)
```

`afterok` runs the child only after the parent succeeds. For an array whose child
elements correspond one-to-one with parent elements, use `aftercorr:$PARENT`
instead; use `afterok:$PARENT` when the child should wait for the whole array.
Keep array throttles on both sides when appropriate, for example
`--array=0-5%3`. Prefer `afterok` over `afterany` for scientific pipelines.

Slurm may reject a dependency on an old or already-completed job with `Job
dependency problem`. Do not bypass that error blindly. First verify the parent
with `sacct -X`, then require a versioned parent output and a completion marker in
the child script:

```bash
PARENT_STATE=$(sacct -X -j "$PARENT_JOB" -n -P -o State | head -1)
PARENT_STATE=${PARENT_STATE%%+*}
test "$PARENT_STATE" = COMPLETED || exit 1
test -f "$PARENT_OUTPUT/COMPLETE" || exit 1
```

The guard must also validate the expected checkpoint/configuration SHA and output
manifest. Submit the child without a controller dependency only after those
checks pass. Never release a dependency-pending job merely because a similarly
named run finished, and never use `afterany` to hide a failed parent. If a parent
timed out or failed, inspect its logs and exact exit code and make a deliberate,
versioned recovery submission.

### Reproducibility and recovery safeguards

- Freeze the experiment matrix, split, labels, hyperparameters, and checkpoint
  before confirmatory runs; reuse verified evidence before rerunning.
- Record every submission immediately: job/array ID, script and code SHA, method,
  fold/seed, checkpoint, environment, expected outputs, and current status.
- Write new results to versioned directories. Preserve raw predictions, targets,
  image/study IDs, metrics, and provenance so aggregates can be
  reproduced without retraining.
- Diagnose with `squeue`, `sacct`, `scontrol`, the job output, and the ledger before
  changing anything. Retry only after diagnosis, within the approved allocation and protocol, and record the new attempt. Cancel only an explicitly identified job under an authorized stop condition or user request; keep the original artifacts.
- Treat missing artifacts, material missing/unexpected backbone keys, failed
  markers, or metric disagreement as missing evidence. Stop and resolve the
  provenance problem instead of inferring a number.
