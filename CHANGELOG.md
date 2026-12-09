# Changelog

All notable changes to Persian Vision OCR will be
documented in this file.

The project uses a semantic versioning strategy
for development milestones and academic releases.

## [1.0.0] - Final Academic and Software Release

### Final academic consolidation and independent validation

- Verified first Linux GitHub Actions run at commit `21ba38d` (78 seconds).
- Corrected stale test badges, project status and malformed roadmap entries.
- Verified Windows executable and tessdata paths containing spaces; matched
  prediction and Persian model SHA-256 on the pilot sample.
- Reproduced all 485 tests in a fresh Windows virtual environment, with 96.88%
  core statement coverage and no broken requirements.
- Reproduced the pilot OCR results, Streamlit dashboard, successful raw-image
  demo and known empty prediction; validated TXT and JSON exports.
- Documented installation recovery from SSL transfer failure and local-path
  misconfiguration; no research dependency versions or frozen results changed.
- Added contribution, software citation and reproducibility documentation.
- Linked the owner-provided [research documentation workspace](https://drive.google.com/drive/folders/1HO2EiPoUv0v2xOoynXANviu9GTj3ZK4J?usp=drive_link); the folder was observed accessible without sign-in; individual document links and private-content review remain separate checks.
- Prepared application version 1.0.0; skipped the intermediate v0.9.0 release.
- Prepared final English and Persian reports, university presentation, defense guide, CV and portfolio updates.
- Prepared GitHub profile updates and reciprocal academic documentation links.
- Verified three successful CI runs through commit `0129167` (latest run: 74 seconds).
- Final tag, publication and backup remain separate release gates.

### Statistical Validation and Security Audit

- Added 19 automated statistical validation tests.
- Verified corpus metrics, paired comparisons, bootstrap
  resampling, permutation testing, and Holm correction.
- Increased the automated test suite to 485 passing tests.
- Maintained 97.15% core statement coverage.
- Measured 61.25% statistical analysis script coverage.
- Measured 87.50% combined statement coverage.
- Audited recorded and installed Python dependencies
  using pip-audit 2.10.1.
- No known dependency vulnerabilities were reported
  at the time of the audit.
- Added a GitHub Actions continuous integration workflow.
- Configured a minimum core statement coverage of 95%.

### Software Quality and Reproducibility

- Corrected the machine-specific PyArrow dependency reference.
- Extended Git ignore rules for local research artifacts.
- Added reproducible test coverage dependencies.
- Established initial core statement coverage of 84.94%.
- Added 20 configuration and dataset tests.
- Added 21 preprocessing and splitting edge-case tests.
- Increased the automated test suite from 425 to 466 passing tests.
- Increased core statement coverage to 95.11% through additional tests.
- Removed four redundant preprocessing function definitions.
- Removed 91 lines of duplicated preprocessing code.
- Achieved 97.15% core statement coverage after refactoring.
- Achieved 100% statement coverage in nine executable core modules.
- Preserved the active preprocessing algorithms and historical research results.

## [0.8.0] - Application Development Milestone

Release publication is tracked separately in the project checklist.

### Academic Demonstration

Implementation commit: `ada2b64`.

- Added a self-authored Persian text-line image and reference transcription.
- Added demo generation with RAQM or Arabic Reshaper / Python BiDi fallback.
- Recorded demo dependencies and public screenshots without redistributing the dataset.
- Documented five exploratory configurations, including empty predictions in both 2× runs.
- Recorded zero CER and WER for two raw-image configurations on this single image.
- Preserved diagnostic failures and separated them from held-out results.
- Verified 425 passing tests (1.58 s) and no broken requirements.

### Interactive Interface

Implementation commits: `d2f8b2d`, `2be3e78`.

- Added local Streamlit Research and Advanced modes, image previews and Persian RTL display.
- Added optional reference-based evaluation, timing, UTF-8 TXT and JSON export.
- Added research dashboard and About page, grouped charts and neutral zero-delta coloring.
- Manually validated the interface and exports.

### Application Performance Benchmark

Implementation commit: `719d4a4`.

- Benchmarked the application service on 100 pilot images.
- Completed 1,000 timed executions and 200 warm-up executions.
- Verified prediction consistency across all timed executions.
- Measured mean research-mode service latency of 61.8715 ms.
- Measured mean research-mode file-to-result latency of 62.8340 ms.
- Measured mean normalization latency of 0.0248 ms.
- Identified OCR recognition as the dominant latency component.
- Documented application-level computational trade-offs.
- Preserved the frozen research protocol and historical results.

### Application Service

Implementation commit: `12cfeb7`.

- Installed and validated Streamlit 1.68.0.
- Recorded application dependencies.
- Implemented a modular OCR application service.
- Added image decoding and input validation.
- Integrated existing preprocessing and OCR modules.
- Integrated all Persian normalization presets.
- Added research configuration and advanced settings.
- Implemented optional CER and WER evaluation.
- Added component-level and total service timing.
- Implemented JSON-compatible result serialization.
- Added 55 application service tests.
- Verified 425 passing automated tests.
- Validated real Tesseract integration using a pilot image.
- Verified original image and source file preservation.
- Preserved the frozen research protocol and results.

## [0.7.0] - Research Milestone

Tagged research snapshot: `1748daa`. Historical development entries below cover work leading to this milestone, including intervening normalization and preprocessing work.

### Documentation Synchronization

- Updated README and roadmap to reflect completed experimental research.
- Recorded research commit traceability and reproduction commands.
- Preserved historical measurements and distinguished pending publication tasks.

### Final Statistical Analysis

Implementation commit: `19d885e`

- Completed paired statistical analysis on 3,000
  held-out test images.
- Performed 10,000 stratified bootstrap iterations.
- Performed 10,000 paired permutation iterations.
- Applied Holm correction to three primary CER comparisons.
- Observed statistically significant CER reductions
  for image preprocessing, text normalization,
  and their combination.
- Achieved 25.3891% relative CER reduction.
- Achieved 33.2012% relative WER reduction.
- Recorded a combined CER reduction of 6.8711
  percentage points.
- Estimated a 95% confidence interval for the
  combined CER change of [-7.5578, -6.1928].
- Identified exploratory background-dependent preprocessing effects.
- Recorded Holm-adjusted primary p-values of approximately 0.000300.
- Documented inconclusive texture-specific preprocessing effects.
- Documented inconclusive CER interaction effects.
- Preserved all original held-out evaluation results.
- Verified 370 passing automated tests.

### Final Held-out Evaluation

Runner commit: `9335706`; frozen protocol: `dcb6655`.

- Completed the frozen evaluation on 3,000 held-out images.
- Generated 12,000 paired experimental observations.
- Verified consistency across all 6,000 OCR prediction groups.
- Reduced corpus CER from 27.0634% to 20.1922%.
- Reduced corpus WER from 52.7011% to 35.2037%.
- Achieved approximately 25.39% relative CER reduction.
- Achieved approximately 33.20% relative WER reduction.
- Reduced total character errors by 15,678.
- Increased exact matches from 103 to 297.
- Documented increased empty predictions and estimated latency.
- Preserved the frozen protocol without test-based tuning.

### Ablation Study

- Completed factorial ablation analysis using
  32,000 reused development evaluation records.
- Quantified independent image preprocessing
  and text normalization effects.
- Selected bicubic 2x upscaling with PSM 7.
- Selected N11_conservative_digits as the
  conservative final normalization policy.
- Achieved 18.6289% prediction-only corpus CER
  and 32.8532% corpus WER on the development subset.
- Recorded 27.92% relative CER reduction.
- Observed normalization-related CER improvements
  in 99 images with no observed deterioration
  across the 1,000 development images.

### Experimental Protocol Freeze

- Established the final four-condition experiment.
- Defined paired statistical comparisons and
  confidence interval estimation procedures.
- Recorded the selected OCR and normalization
  configurations before held-out testing.

### Combined OCR Evaluation

- Completed 100,000 combined development evaluations
  using 20 image/PSM configurations and five normalization
  presets.
- Preserved the original development OCR results.
- Verified raw metric reproduction, normalization
  idempotence, and ZWNJ preservation.
- Achieved 18.1126% symmetric corpus CER with
  bicubic 2x upscaling, PSM 7, and N13_extended.
- Achieved 18.5816% prediction-only corpus CER
  under the same configuration.
- Distinguished recognition improvements from
  evaluation-policy-dependent metric reductions.

### Development Evaluation

- Completed 20,000 OCR observations on 1,000
  development images.
- Evaluated ten image configurations across
  two OCR segmentation modes.
- Implemented fingerprint-based experiment
  checkpointing and resume support.
- Reduced PSM 7 corpus CER from 25.8441%
  to 18.7681% using 2x bicubic upscaling.
- Reduced corpus WER from 51.8837% to 33.3333%.
- Recorded 27.38% relative CER reduction.
- Preserved the held-out test subset.

### Image Upscaling

- Implemented bicubic image upscaling with 2x and 3x scale factors.
- Added 20 dedicated resizing tests.
- Increased the project-wide test suite to 370 passing tests.
- Completed 600 paired pilot upscaling observations.
- Reduced PSM 7 corpus CER from 28.6935% to 18.6120%
  using 2x bicubic upscaling.
- Reduced PSM 7 corpus WER from 57.4667% to 34.3333%.
- Identified background-dependent upscaling performance.
- Recorded accuracy-latency trade-offs and increased
  empty-prediction counts.

### Research Planning Revisions

- Revised English and Persian research proposals.
- Refined experimental design and research hypotheses.
- Established documentation version management.
- Created a research progress log.
- Created an academic portfolio evidence register.

### Persian Text Normalization

- Implemented 14 configurable normalization presets and 163 normalization/preset tests.
- Reached 350 passing tests at the Phase 06 milestone.
- Completed 4,200 pilot normalization observations
  across 14 presets and three OCR segmentation modes.
- Implemented symmetric and prediction-only evaluation.
- Verified raw baseline metric reproduction.
- Verified normalization idempotence on pilot data.
- Preserved original OCR outputs and reference annotations.

### Preliminary Research Findings

- Reduced PSM 6 symmetric corpus CER from 27.4054%
  to 26.7780% using the extended normalization preset.
- Reduced PSM 7 symmetric corpus WER from 57.4667%
  to 56.0667%.
- Identified Arabic-Persian character mapping as the
  most effective individual normalization operation
  for PSM 6 on the pilot subset.
- Identified evaluation-policy-dependent effects of
  ZWNJ removal.

### Preliminary Preprocessing Findings

- Completed 3,400 paired preprocessing OCR observations
  across 17 presets and two segmentation modes.
- Verified all 200 historical raw OCR predictions.
- Achieved consistent predictions across all timed
  and warm-up OCR executions.
- Observed no corpus CER improvement over the raw
  baseline among the evaluated preprocessing presets.
- Identified improved corpus WER using bilateral
  filtering with PSM 7.
- Retained negative experimental findings for
  scientific analysis and reproducibility.

## [0.5.0] - Historical Milestone (Release Publication Unverified)

Initial versioned research milestone at `92ee424`. Local tag was recorded; remote tag and GitHub release publication remain unverified. Historical limitations below describe that snapshot, not the current project.

This version consolidates the completed dataset,
preprocessing, and Persian OCR infrastructure.

### Added

- Modular Tesseract OCR integration.
- Persian language recognition.
- Configurable OEM and PSM settings.
- Character Error Rate (CER).
- Word Error Rate (WER).
- Character and word error decomposition.
- Six-image comparative PSM experiment.
- Full 100-image pilot OCR baseline.
- Background-level recognition analysis.
- Font and font-size analysis.
- Distortion and blur analysis.
- Empty prediction analysis.
- Paired PSM comparison.
- Model SHA-256 verification.
- OCR runtime environment management.
- Model directory portability validation.
- Automated OCR and metric tests.

### Research Results

- 300 full-pilot image-mode observations.
- 18 preliminary image-mode observations.
- PSM 6 corpus CER: 27.4054%.
- PSM 7 corpus WER: 57.4667%.
- Consistent predictions across all 300 full-pilot
  image-mode conditions.
- 187 passing automated project tests.

### Documentation

- Consolidated research README.
- Updated project roadmap.
- Documented OCR environment and portability.
- Documented preliminary OCR findings and limitations.
- Established versioning and documentation standards.

### Known Limitations at v0.5.0

- Final held-out test evaluation is pending.
- Persian text normalization is not yet implemented.
- Comparative preprocessing accuracy evaluation is pending.
- Exact upstream Persian model revision is unverified.
- Cross-platform compatibility is unverified.
- Alternative OCR engine evaluation remains optional.

## Historical Development

The following milestones were completed before the
initial versioned milestone.

### Persian OCR Implementation

Implementation commit: `5ae519b`

Documentation commit: `572ff04`

- Persian OCR engine implementation.
- Quantitative recognition evaluation.
- Pilot baseline experiments.
- OCR runtime portability.
- 187 passing automated tests at milestone completion.

### Image Preprocessing

Implementation commit: `ed00dd1`

- Image validation and grayscale conversion.
- Noise reduction and contrast enhancement.
- Image binarization.
- Morphological processing.
- Configurable preprocessing pipeline.
- 17 experimental preprocessing presets.
- 1,700 pilot preprocessing observations.
- 157 passing automated tests at milestone completion.

### Dataset Preparation and EDA

Implementation commit: `579a3de`

- IDPL-PFOD dataset validation.
- 30,138 validated images.
- Exploratory dataset analysis.
- Metadata cleaning.
- Reproducible experimental partitioning.
- Reference-text grouping constraints.
- Preliminary ground-truth quality inspection.
- 15 passing automated tests at milestone completion.

### Repository and Environment Setup

Repository setup commit: `24e5cf7`

- Python development environment.
- Dependency management.
- Initial project structure.
- Git and GitHub configuration.
- MIT source-code license.
- Initial research documentation.
