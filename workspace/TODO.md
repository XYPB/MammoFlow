# TODO: MICCAI 2026 Camera-Ready and Code Release

This checklist is based on the current repository state and the MICCAI 2026 camera-ready guidelines:
https://conferences.miccai.org/2026/en/CAMERA-READY-SUBMISSION-GUIDELINES.html

## P0: Submission-Critical

- [x] Confirm the real camera-ready deadline with CMT/MICCAI. The MICCAI page is internally inconsistent: the date summary says Friday, June 26, 2026, while the camera-ready upload/naming text says Friday, June 25, 2026 at 23:59 Pacific Time.
- [x] Confirm the 4-digit paper submission ID `3745`; use it consistently in all final filenames.
- [x] Prepare the required single upload archive named `MICCAI2026-3745.zip`.
- [x] Include the final paper PDF named `Paper-3745.pdf`. Created `/home/xypb/miccai26_mammoflow/Paper-3745.pdf`.
- [x] Include a LaTeX source folder named `LatexSource-3745` containing only compile-required `.tex`, `.bib`, `.cls`, `.bst`, figure, style, and font files.
- [x] Rename the license form to `LicenseToPublish-3745.pdf` using the provided PDF version.
- [x] Remove `LicenseToPublish-MICCAI2026MainConference.docx:Zone.Identifier` from the release/submission package.
- [x] Suggested cleanup command for generated/unneeded local files, to run manually: `rm -rf /home/xypb/miccai26_mammoflow/LicenseToPublish-MICCAI2026MainConference.docx:Zone.Identifier /home/xypb/miccai26_mammoflow/mammo_flow_tex/build`
- [x] Create and include `ChangeAfterReview-3745.txt` with a bulleted list of reviewer/Area Chair changes. Do not add new results or experiments.
- [x] Ensure one main-conference author registration is paid by the deadline and enter the registration number in CMT.
- [x] Verify CMT metadata exactly matches the final paper: title capitalization, author spelling, author order, corresponding author, and corresponding author email.

## P0: LaTeX Camera-Ready Compliance

- [x] Add `%index{Last Name, First Name}` lines for every author immediately after `\author{...}` in `mammo_flow_tex/main.tex`, as required for LaTeX submissions.
- [x] Verify all authors are written in first-name last-name form, without abbreviated first names.
- [x] Verify the corresponding author in CMT matches the corresponding author and email shown in the paper.
- [x] Confirm the final paper is fully unanonymized and remove stale anonymized-submission comments where possible.
- [x] Update the stale template comment in `mammo_flow_tex/main.tex` that still says MICCAI 2025.
- [x] Verify `\noindent\textbf{Disclosure of Interests}` in `mammo_flow_tex/parts/4_conclusion.tex` satisfies Springer's required disclosure wording and placement.
- [x] Verify the acknowledgment/disclosure ending follows the latest Springer LNCS template conventions.
- [x] Check page length after final compile: compiled PDF is 10 pages total.
- [x] Remove or justify all formatting-compression macros and commands that may violate Springer rules, especially custom `\mysection`, `\mysubsection`, `\mypar`, `\setlength{\tabcolsep}{...}`, and `\resizebox{...}` usage.
- [x] Check that no margins, fonts, vertical spacing, or template parameters have been modified outside the allowed LNCS template behavior.
- [x] Check all figures remain understandable in black and white.
- [x] Remove color from text, tables, and equations unless explicitly allowed; the MICCAI page states Springer does not support color in text, tables, or equations.
- [x] Verify bibliographic formatting strictly follows Springer LNCS style, especially MICCAI proceedings citations.
- [x] Deduplicate `mammo_flow_tex/ref.bib`; `hwang2023image` appeared twice.
- [x] Remove unused bibliography entries if they are not needed for the final paper.
- [x] Replace the abstract footnote "Code and pretrained model will be released." with the release URL `https://github.com/XYPB/MammoFlow`.
- [x] Compile the final LaTeX and inspect the PDF/log for warnings, missing references, overfull boxes, figure/table placement, and page count. Build passed with no undefined refs/citations and no overfull boxes.

## P1: LaTeX Source Package Cleanup

- [x] Keep `mammo_flow_tex/llncs.cls` and `mammo_flow_tex/splncs04.bst` only if they are the latest Springer LNCS versions required by MICCAI/Springer. `llncs.cls` is version 2.24 (29-Jan-2024).
- [x] Remove commented-out old author blocks and anonymized blocks from the final source package.
- [x] Remove commented-out old table values and old figure spacing comments from `mammo_flow_tex/floats/*.tex` where they are not needed.
- [x] Normalize title/running title if the accepted title or CMT title changed.
- [x] Verify figure files in `mammo_flow_tex/figs/` are the final versions and compile without external dependencies.
- [x] Confirm all figure/table captions are final, self-contained, and match the accepted results.
- [x] Confirm no patient identifiers or protected metadata are embedded in figures or generated PDFs.

## P0: Code Release Security and Privacy

- [ ] Revoke and rotate the hard-coded Hugging Face token currently present in `mammo_sd/dataset/constants_val.py` and `mammo_sd/models/utils.py`.
- [x] Replace hard-coded tokens with environment-variable access, for example `HF_TOKEN` or standard Hugging Face authentication. Done in the `MammoFlow` release copy; original `mammo_sd` remains untouched.
- [ ] Scan the full repository history before public release to ensure the token is not preserved in git history.
- [ ] Review notebooks for embedded outputs, paths, credentials, or patient-related metadata before release.
- [x] Strip outputs from `mammo_sd/test.ipynb`, `mammo_sd/plot_miccai.ipynb`, and `mammo_sd/pectoral-segmentation.ipynb`, or remove/archive them outside the public release. Notebooks were excluded from `MammoFlow`.
- [x] Verify no real mammogram data, derived private metadata, temporary samples, or protected health information are committed. No data, notebooks, runs, logs, weights, or generated samples were copied into `MammoFlow`.
- [x] Add explicit dataset access notes and license/terms links for CSAW, VinDr-Mammo, and RSNA rather than distributing any restricted data. Added release README dataset-access notes.

## P1: Code Release Structure

- [x] Create a new git repo for the code release/project page. Initialized `/home/xypb/miccai26_mammoflow/MammoFlow` with a dummy `README.md`, added `git@github.com:XYPB/MammoFlow.git` as `origin`, and pushed `main`.
- [x] Decide the public repository layout: either release `mammo_sd` as the root repo or restructure this folder so paper, code, and release assets are clearly separated. Release code is placed under `MammoFlow/`; `mammo_sd/` is untouched.
- [x] Add a repository-level `LICENSE` for the code release. Added MIT `MammoFlow/LICENSE`.
- [x] Add a `CITATION.cff` or BibTeX citation block for MammoFlow.
- [x] Add a clear project title and paper link to `mammo_sd/README.md`. Added public-facing project title and citation section to `MammoFlow/README.md` instead of editing `mammo_sd`.
- [x] Replace the current README's internal environment notes with public installation instructions.
- [x] Add a `requirements.txt`, `environment.yml`, or `pyproject.toml` with pinned/tested dependencies. Added `MammoFlow/requirements.txt` and `MammoFlow/environment.yml` with PyTorch 2.5.1 and CUDA toolkit 12.4 pins.
- [x] Document Python, CUDA, PyTorch, diffusers, transformers, accelerate, and GPU requirements.
- [x] Remove the README instruction to edit a local Conda package path (`/home/yd344/.../accelerate/...`) and replace it with a reproducible version pin or patch note.
- [x] Add `.gitignore` entries for model weights, generated images, logs, notebook checkpoints, local environment files, and submission zips.
- [x] Decide whether the many internal `.sbat` experiment scripts should be released, reduced to canonical scripts, or moved under `scripts/archive/`. Excluded `.sbat` files and added canonical portable bash scripts.

## P1: Reproducibility Documentation

- [x] Identify the canonical training entry point for the paper method, likely `mammo_sd/train_sd35_lora_mv.py`. Canonical release entry point is `MammoFlow/train_sd35_lora_mv.py`.
- [x] Identify the canonical inference entry point, likely `mammo_sd/inference_sd35_lora.py`. Canonical release entry point is `MammoFlow/inference_sd35_lora.py`.
- [ ] Identify the canonical evaluation entry points for FID, FrD, alignment/EMD/JSD, downstream classification, and reader-study statistics.
- [x] Provide exact commands for reproducing the main paper model and each major result table. Added exact main-model training and generation commands; some table-specific evaluation/statistics commands remain to be expanded.
- [ ] Provide small smoke-test commands that run without private data, possibly using synthetic dummy images.
- [x] Document expected input dataset structure for CSAW, VinDr-Mammo, RSNA, and generated synthetic data.
- [x] Replace hard-coded local paths such as `~/project/mammo_sd/data`, `/home/yd344/...`, and Yale cluster paths with CLI arguments or environment variables. Done in `MammoFlow` release files.
- [x] Document where pretrained weights will be hosted, how to download them, and any license restrictions from Stable Diffusion 3.5 and dataset terms. Added placeholder weights section and license/terms notes.
- [x] Add seed, hardware, precision, batch-size, and training-step details matching the paper.
- [ ] Add checksums or model-card metadata for released pretrained weights.
- [x] Add an explicit medical-use disclaimer: research code only, not for clinical diagnosis.

## P2: Code Quality Cleanup

- [x] Remove dead or legacy code paths unrelated to MammoFlow release, such as older SD/SDXL/DiT experiments if not needed. Legacy SD/SDXL/DiT training scripts and notebooks were excluded from `MammoFlow`.
- [ ] Rename misspelled or ambiguous scripts where practical (`meduim`, `effinet`, `cnacer`, etc.) or hide them from the public-facing workflow.
- [x] Convert important scripts from ad hoc experiment files to documented CLIs with `--help` examples. Converted dataset preparation scripts and canonical training/inference wrappers.
- [ ] Add minimal import/smoke tests for key modules: dataset loading, alignment loss, training argument parsing, inference argument parsing, and evaluation metrics.
- [ ] Add formatting/linting configuration if desired, for example `ruff` and `black`.
- [ ] Add type or shape assertions around multiview image concatenation, pectoral masking, and EMD alignment code.
- [ ] Review `mammo_sd/models/layers/block.py` FIXME and decide whether it affects released behavior.
- [x] Confirm all required third-party packages are listed, including `opencv-python`, `pydicom`, `scikit-image`, `scipy`, `lpips`, `open_clip_torch`, `pytorch-fid`, `timm`, `wandb`, `argostranslate`, `googletrans`, `textblob`, `textaugment`, and `nltk`. Removed stale `cosine-annealing-warmup` from the release requirements after verifying the released code no longer imports it.
- [ ] Make optional dependencies optional in code paths where possible, especially `wandb` and notebook-only packages.

## P2: Final Validation

- [x] Build the final camera-ready PDF. Created `/home/xypb/miccai26_mammoflow/Paper-3745.pdf` from `mammo_flow_tex/main.tex`.
- [x] Build the final `MICCAI2026-3745.zip` and inspect its directory tree before upload.
- [x] Open the zip in a fresh directory and compile `LatexSource-3745`; extracted text matches `Paper-3745.pdf`.
- [ ] Run at least one documented inference command from a clean environment.
- [ ] Run at least one documented evaluation smoke test from a clean environment.
- [ ] Tag the camera-ready/release state in git after final verification.
- [ ] Prepare a short release note linking the paper, code, pretrained model, and known limitations.
