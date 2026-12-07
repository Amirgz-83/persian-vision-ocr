# Changelog

All notable changes to Persian Vision OCR will be
documented in this file.

The project uses a semantic versioning strategy
for development milestones and academic releases.

## [Unreleased]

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
  using 20 image configurations and five normalization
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

### Planned

- Persian-specific Unicode normalization.
- Arabic-Persian character mapping.
- Configurable text normalization policies.
- Raw versus normalized OCR evaluation.
- Development-set comparative experiments.
- Final held-out test evaluation.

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

## [0.5.0] - Pending Release

Initial versioned research milestone.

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
- Configurable Persian text normalization module.
- Unicode NFC and Arabic-Persian character mapping.
- Optional digit, diacritic, whitespace, directional
  mark, Tatweel, and ZWNJ handling.
- Fourteen experimental normalization presets.
- 163 normalization and preset unit tests.
- 350 passing tests across the project.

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

- Revised English and Persian research proposals.
- Refined experimental design and research hypotheses.
- Established documentation version management.
- Created a research progress log.
- Created an academic portfolio evidence register.

### Known Limitations

- Final held-out test evaluation is pending.
- Persian text normalization is not yet implemented.
- Comparative preprocessing accuracy evaluation is pending.
- Exact upstream Persian model revision is unverified.
- Cross-platform compatibility is unverified.
- Alternative OCR engine evaluation remains optional.

## Historical Development

The following milestones were completed before the
first versioned release.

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
