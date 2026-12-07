# Changelog

All notable changes to Persian Vision OCR will be
documented in this file.

The project uses a semantic versioning strategy
for development milestones and academic releases.

## [Unreleased]

### Planned

- Persian-specific Unicode normalization.
- Arabic-Persian character mapping.
- Configurable text normalization policies.
- Raw versus normalized OCR evaluation.
- Development-set comparative experiments.
- Final held-out test evaluation.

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
