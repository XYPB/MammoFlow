# Workspace handoff — 2026-09-10

This branch preserves the working context of
`/home/xypb/miccai26_mammoflow` in the existing
[XYPB/MammoFlow repository](https://github.com/XYPB/MammoFlow).
The workspace parent is not itself a Git repository. The release repository,
legacy research repository, and Pages worktree were clean at inventory time;
paper sources and the main TODO were outside Git and are now included here.
No training, evaluation, submission, deployment, or job cancellation was performed
for this sync. Do not merge this archive into `main` without a separate review.

## Current state and provenance

| Item | Recorded state | Evidence and limits |
| --- | --- | --- |
| Release code | Local `main` at `54a41101d69628d93b686d4ddeac493f8089aaec`; remote matched when inspected | Code remains at this checkout's root. README includes paper/project links, installation, train/infer/evaluate commands. This sync did not validate execution. |
| Legacy research source | Local `master` at `379b5d9764a44f143902ee7d0e9225107ebd36a0` | Sanitized snapshot in [workspace/mammo_sd](../workspace/mammo_sd/). Its separate Git history was not imported because it can contain credentials. |
| Project page | `gh-pages` at `187d63b2881a00b29851297efd9a0bbdec5c5b1b` | [Snapshot](../workspace/MammoFlow-gh-pages/) includes HTML/CSS/JS/images; no deployment performed. |
| Camera-ready package | Historical TODO marks paper/package preparation and registration/metadata checks complete | [TODO](../workspace/TODO.md), [review changes](../workspace/ChangeAfterReview-3745.txt), [paper](../workspace/Paper-3745.pdf), and [submission source](../workspace/MICCAI2026-3745/LatexSource-3745/). CMT/payment state was not independently checked. |
| Paper build | Saved log reports 10 pages, 1,533,664 bytes | [Build log](../workspace/mammo_flow_tex/build/main.log) and [built PDF](../workspace/mammo_flow_tex/build/main.pdf) preserved. This sync checked source references and artifact identity without recompiling. |
| Historical experiment scripts | 252 configurations, execution status unknown | [Script index](sync/historical-script-index.json) records directives, environment commands and output arguments. Script existence, names, comments, and `resume_from_checkpoint=latest` do not establish launch or completion. No concrete scheduler job IDs were found. |
| Exploratory notebooks | Saved outputs demonstrate historical cell execution, including failures | [Text evidence](sync/notebook-text-outputs.jsonl) retains 218 output records keyed by zero-based cell/output indices. They are preliminary diagnostics, not accepted paper results. |
| Paper results | Values preserved as reported in the manuscript | [Main table](../workspace/mammo_flow_tex/floats/tab1_main.tex), [ablation](../workspace/mammo_flow_tex/floats/tab2_ablation.tex), [classification/reader study](../workspace/mammo_flow_tex/floats/tab3_4_human_classification.tex). Raw predictions, sample manifests, checkpoint identities and complete evaluation logs are absent locally; independent verification is pending. |

The historical [TODO](../workspace/TODO.md) remains unchanged. Its checked boxes
describe prior work; some are broader than their notes (for example, exact
table-specific evaluation commands remain pending). The legacy README's TODO is
older than the release and must not override the current implementation.

## Resume on a new device

Clone the branch into a fresh directory, using your own GitHub authentication:

```bash
git clone --branch docs/workspace-sync-20260910 --single-branch \
  git@github.com:XYPB/MammoFlow.git MammoFlow-workspace
cd MammoFlow-workspace
git status --short --branch
git rev-parse HEAD
```

Compare the commit with the sync completion message. Read [AGENTS.md](../AGENTS.md),
this handoff, and the [historical TODO](../workspace/TODO.md). Work on the release
code from the checkout root. The `workspace/` tree preserves the former sibling
layout: references to `/home/xypb/miccai26_mammoflow/<path>` in old notes generally
map to `workspace/<path>` here, except `MammoFlow/<path>`, which maps to the root.
There is no need to recreate the old absolute directory or copy `.git` directories.

For GPU work follow the existing [installation guide](../README.md#installation),
[environment.yml](../environment.yml), and [requirements.txt](../requirements.txt).
The recorded release stack is Python 3.10, PyTorch 2.5.1, CUDA 12.4. The legacy
[environment export](../workspace/mammo_sd/environment.yml) records a different,
machine-specific `diffuser` environment, including an absolute Conda prefix; it
is historical evidence, not a portable lockfile. Notebook diagnostics also mention
a Python 3.11 `clip` environment. Do not conflate these environments. No dependencies
were installed or GPU smoke tests run by this sync.

Acquire Hugging Face access and configure `HF_TOKEN` or normal local login yourself.
No credentials/authentication files are included. Request authorized dataset access
and restore the exact metadata/splits/checkpoints before attempting reproduction.
The root train/infer scripts retain their documented commands; do not execute them
until the job checks and missing-artifact review below are complete.

For paper editing, use [workspace/mammo_flow_tex/main.tex](../workspace/mammo_flow_tex/main.tex).
The class, bibliography style, bibliography, parts, floats and figures are bundled.
With TeX Live and `latexmk` available, a future build can use:

```bash
cd workspace/mammo_flow_tex
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build main.tex
```

This command was not rerun for the sync. The separately preserved submission
source is the historical submitted-package copy; retain it unchanged when editing
the working manuscript. Signed publishing forms must be retrieved privately.

## Running jobs: inspect before launching

At sync time the local process-name check found no Python/training/Accelerate/
torchrun processes. This does not establish remote inactivity. `ssh -O check
bouchet` found no active control socket; a bounded batch-mode queue query failed
because `bouchet.ycrc.yale.edu` could not be resolved. Cluster job status and job
IDs remain **unknown**, and no watcher was created. No jobs were modified.

On a device with institutional network access, configure your own `bouchet` SSH
alias and authenticate interactively if needed. See the [Bouchet runbook](bouchet.md).
Inspect read-only state first:

```bash
ssh bouchet
squeue -u "$USER" -o "%.18i|%.12T|%.12M|%.12l|%.80R|%.50j"
# Historical scripts use generic job names such as bash: inspect command/workdir.
scontrol show job <JOB_ID>
sacct -X -u "$USER" -S 2026-06-01 --parsable2 \
  -o JobIDRaw,State,ExitCode,Elapsed,Start,End,JobName
ls -ld ~/project/mammo_sd ~/project/mammo_sd/logs ~/project/mammo_sd/runs
```

Replace `<JOB_ID>` with an actual discovered ID, and adjust the accounting date
range if the relevant run is older. Match `WorkDir`, `Command`, `StdOut`, run name,
config and checkpoint identity to the saved scripts. Historical logs are typically
`~/project/mammo_sd/logs/%x_%j.out`; `%j` is a template, not a recorded job ID.
Record discovered jobs and artifact evidence here before launching duplicates.
Slurm completion alone is not scientific verification.

## External artifacts and omissions

The [file inventory](sync/workspace-inventory.json) accounts for all 512 original
non-Git-metadata files, including hidden/ignored files: 444 were exported and 68
omitted. It records original location, byte size, Git state, exported destination,
and the reason for omission. Exported source content totals about 14.7 MB before
new handoff/manifests. PDF/image and notebook identities are recorded with SHA-256.
The original repositories, files, branches and ignored bytecode remain untouched.
The workspace's `.git`, `.agents`, and `.codex` top-level directories were empty;
Git internals, clone metadata and task scratch files are not exported.

| Material | Location/purpose | Retrieval requirements |
| --- | --- | --- |
| Training logs, checkpoints and generated outputs | Historical `~/project/mammo_sd/logs`, `runs`, and named run subdirectories on Bouchet; also `/home/xypb/mammo_sd/runs` and `/home/xypb/mammo_diff/runs` in notebook sources | Not present in this workspace; remote existence/size unknown. Inspect authorized storage, inventory exact artifacts and sizes, record job/code/config/split/seed identities, then transfer selected files privately and verify checksums. Do not bulk-copy runs. |
| CSAW, VinDr-Mammo, RSNA, EMBED images and metadata | Historical `~/project/mammo_sd/data`, `/mnt/f`, `/mnt/h`, `/mnt/j`, and `data/` references | Dataset permissions and original split manifests required. These are path clues, not availability guarantees. No datasets or patient metadata files are bundled. |
| External FrD implementation | Legacy `fd_compute.sh` changes to `../frd-score/frd_v1/compute_frd.py` | Missing from this workspace. Recover the exact implementation and version from approved original storage; do not substitute a different metric silently. |
| Pretrained model/released weights | README still says forthcoming; Hugging Face upstream model ID is in scripts | No selected transformer checkpoint, checksum, model card, or release artifact is present. Locate and verify before inference. |
| Notebook restricted content | Original three `mammo_sd/*.ipynb` files under the source workspace | Exported notebooks retain sanitized source with cleared outputs. Embedded PNG/HTML and seven whole patient-related/pixel/mask outputs are omitted. Retrieve originals through approved private transfer only. [Per-output inventory](sync/notebook-output-inventory.json) preserves cell/output identities; safe text remains in JSONL. |
| Publishing license forms | Root DOCX/PDF and `MICCAI2026-3745/LicenseToPublish-3745.pdf` | Omitted as potentially signed/private publishing records; authorized private transfer from the source device if needed. Exact file sizes are inventoried. |
| Submission ZIP | `MICCAI2026-3745.zip` | Omitted because it embeds the license; paper, source and review-change text are separately included. Retrieve original privately for submission evidence. |
| Python bytecode / SyncTeX | 63 `.pyc` files and `mammo_flow_tex/build/main.synctex.gz` | Omitted as regenerable caches. Build diagnostics and other small build files are preserved. |

[External path references](sync/external-path-references.json) list 43 distinct
historical absolute/home paths with source references. Large external datasets,
weights and logs were not downloaded merely to size them. Their size and current
availability must be established on authorized storage before transfer.

Two legacy token literals were replaced with `os.environ.get("HF_TOKEN")` in the
export. Patient-example filenames and clinical prompts were sanitized in the
exported source, including two release files. The [redaction manifest](sync/redaction-manifest.json)
identifies changed locations without recording secrets. Local originals are intact.
The historical TODO to revoke/rotate the exposed token remains unresolved; this
sync neither rotates credentials nor imports legacy Git history.

## Known issues and next steps

1. Restore network/cluster access and identify any active jobs and their log paths
   before launching anything. No concrete job IDs are available locally.
2. Resolve the outstanding credential rotation/history audit from the historical
   TODO. Export redaction does not invalidate a previously exposed token.
3. Locate selected checkpoints, raw predictions/targets, immutable splits, metric
   implementations and reader-study records. Preserve privacy, verify identity,
   and link those records to the manuscript tables before accepting reproduction.
4. Expand table-specific evaluation commands and clean-environment inference/eval
   smoke checks. `compute_frd.py` is absent. Weight checksums/model cards and a
   verified release tag remain pending.
5. Preserve notebook failure evidence: `NameError` for `pair_aligned` (pectoral
   cell 39), `IndexError` (cell 84), ECC non-convergence (cell 64), and kernel-crash
   outputs in pectoral cell 77, plot cell 1, and test cell 12. These outputs support
   cell-order/data-pairing/convergence investigation; crash root causes are not
   established. Do not treat saved losses or aggregate diagnostics as validated
   paper metrics. The legacy README also records an Accelerate import workaround.
6. Review the existing `drop_path2` FIXME in `models/layers/block.py` before deciding
   whether it affects the released path. No model behavior was changed for this sync.

Historical Slurm scripts can contain multi-day allocations, `git pull`, broad
`scp`, site-specific accounts/partitions, and automatic checkpoint resume. The
archive preserves those commands for provenance; use the canonical root scripts
and an explicitly reviewed configuration for future execution.

## Sync verification

See [validation.json](sync/validation.json) for staged-file coverage, internal
documentation/source references, artifact identity, notebook evidence accounting,
credential-pattern review, and source-workspace preservation checks. No expensive
experiments were rerun. The final commit and exact remote match are reported in the
sync completion message; Git itself provides the immutable commit identity.
