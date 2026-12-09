# Persian Vision OCR

### A Comparative Study of Image Preprocessing and Persian-Specific Text Normalization for Optical Character Recognition

[![Python CI](https://github.com/Amirgz-83/persian-vision-ocr/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Amirgz-83/persian-vision-ocr/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.12-blue)
![Computer Vision](https://img.shields.io/badge/Computer%20Vision-OpenCV-green)
![NLP](https://img.shields.io/badge/NLP-Persian-orange)
![OCR](https://img.shields.io/badge/OCR-Tesseract-red)
![Local Tests](https://img.shields.io/badge/Local%20Tests-485%20Passed-brightgreen)
![License](https://img.shields.io/badge/License-MIT-blue)
![Version](https://img.shields.io/badge/Version-1.0.0-blue)
![Core Coverage](https://img.shields.io/badge/Core%20Coverage-97.15%25-brightgreen)

## Overview

Persian Vision OCR is an academic research project investigating
the effects of image preprocessing and Persian-specific text
normalization on optical character recognition performance.

The project combines computer vision, OCR, natural language
processing, quantitative evaluation, and reproducible
experimental methodology.

The current implementation includes validated dataset processing, 17
conventional image preprocessing presets, bicubic upscaling, a modular
Tesseract OCR interface, 14 Persian text normalization presets, and
reproducible statistical evaluation.

The held-out experiment and statistical analysis are complete. The
interactive application and its performance benchmark are implemented and validated locally.
Software quality assurance includes automated regression and statistical tests,
Linux continuous integration, a dependency vulnerability audit, and independent
Windows installation and application validation. Persian Vision OCR v1.0.0 consolidates the validated scientific research,
interactive OCR application, software quality assurance, reproducibility assessment,
and final academic documentation. Publication status is tracked in the project checklist.

## Interactive Application (introduced in v0.8.0)

The local Streamlit interface provides Research and Advanced modes, image upload
and validation, original/processed previews, right-to-left Persian output, optional
reference-based CER/WER, service timing, and UTF-8 TXT/JSON exports. The research
dashboard presents historical held-out results rather than live application metrics.

After installing the dependencies and configuring Tesseract with `fas.traineddata`
(see Installation below), run from the project root:

```bash
python -m streamlit run app.py
```

Open the local URL printed by Streamlit. The application does not require the
research dataset for recognition of user-provided images. Research mode uses
`U01_cubic_2x`, `N11_conservative_digits`, OEM 1 and PSM 7. Advanced settings are
exploratory. The supported scope is printed Persian text lines, not validated
full-page or handwritten recognition.

### Original demonstration

![Recognition workspace](assets/screenshots/01_Recognition_Workspace.png)

The screenshot records a development build using the original synthetic Persian
text-line image, not a held-out dataset image. To reproduce this demonstration,
load [persian_demo.png](assets/demo/persian_demo.png), select Advanced mode,
`P00_raw`, `N11_conservative_digits`, OEM 1 and PSM 7, and enter the
[reference text](assets/demo/persian_demo_reference.txt).

![Research dashboard](assets/screenshots/02_Research_Dashboard.png)

The diagnostic comparison below uses one self-authored image (914 × 64 pixels),
with Persian language, OEM 1 and N11 fixed. These are exploratory single runs.

| Condition | Image processing | PSM | Normalized CER | Normalized WER |
| --------- | ---------------- | --: | -------------: | -------------: |
| Research  | Bicubic 2×       |   7 |           100% |           100% |
| D01       | Raw              |   7 |             0% |             0% |
| D02       | Raw              |   6 |             0% |             0% |
| D03       | Bicubic 2×       |   6 |           100% |           100% |
| D04       | Raw              |  13 |        3.7736% |            10% |

The two upscaled runs returned empty predictions. In D04, normalization reduced
CER from 5.6604% and WER from 20%. Zero error in D01 and D02 is a single-image
result under the evaluation policy, not an overall accuracy claim. The frozen
research configuration remains unchanged. See [demo evidence](assets/demo/README.md)
and [failure screenshot](assets/screenshots/04_Research_Mode_Failure.png).

### Application service benchmark

A separate CPU benchmark used 100 pilot images, two configurations, five timed
repetitions and one warm-up per image/configuration (1,000 timed and 200 warm-up
executions). Reference-based evaluation was enabled; prediction consistency was
1,000/1,000 against warm-up and source preservation checks passed.

| Metric (ms)                 | Baseline | Research |
| --------------------------- | -------: | -------: |
| Mean service latency        |  45.3484 |  61.8715 |
| Median service latency      |  45.0823 |  60.4421 |
| P95 service latency         |  56.1012 |  77.1536 |
| Mean file-to-result latency |  46.3307 |  62.8340 |
| Mean OCR latency            |  45.0493 |  61.3494 |
| Mean normalization latency  |   0.0048 |   0.0248 |

Baseline uses P00_raw/N00_raw; Research uses U01_cubic_2x/N11_conservative_digits;
both use fas, OEM 1 and PSM 7. Mean service latency increased by approximately
36.4%, with OCR accounting for approximately 99.16% of research-mode service
latency. Measurements exclude browser rendering, upload transmission, export and
initial engine construction. They are hardware-specific and not independent
accuracy evidence or user-perceived response times.

Benchmark environment: Windows 10, Intel Core i5-9400F, 16 GB RAM, Python 3.12.2.
To reproduce after preparing the matching pilot dataset, model and protocol,
use `python -m scripts.benchmark_application` (preserve original outputs first).
The benchmark predates the two demo-generation dependencies added subsequently.

| Application milestone  | Commit    |
| ---------------------- | --------- |
| Service implementation | `12cfeb7` |
| Streamlit interface    | `d2f8b2d` |
| Interface refinement   | `2be3e78` |
| Performance benchmark  | `719d4a4` |
| Original demonstration | `ada2b64` |

## Current Research Milestones

| Milestone                              | Verified result |
| -------------------------------------- | --------------: |
| Validated Persian text images          |          30,138 |
| Experimental dataset partitions        |               4 |
| Configurable preprocessing presets     |              17 |
| Pilot preprocessing observations       |           1,700 |
| Full pilot OCR observations            |             300 |
| Preliminary PSM observations           |              18 |
| Passing automated tests                |             485 |
| Normalization presets                  |              14 |
| Development OCR observations           |          20,000 |
| Combined development records           |         100,000 |
| Held-out test images                   |           3,000 |
| Held-out paired observations           |          12,000 |
| Timed application benchmark executions |           1,000 |

The preprocessing and OCR observations represent experimental
conditions rather than independent dataset images.

## Final Held-out Results

The selected pipeline uses bicubic 2× upscaling, pretrained Tesseract
(`fas`, OEM 1, PSM 7), and `N11_conservative_digits`. Configuration
selection used pilot and development data before the test protocol was frozen.

| Condition                    | Corpus CER | Corpus WER |
| ---------------------------- | ---------: | ---------: |
| A — Original image, raw text |   27.0634% |   52.7011% |
| B — Upscaling only           |   20.3263% |   35.6437% |
| C — Normalization only       |   26.9455% |   52.4344% |
| D — Combined                 |   20.1922% |   35.2037% |

**Relative reductions: 25.39% CER and 33.20% WER on 3,000 held-out images.**

Primary results use prediction-only evaluation with the original reference
under the established trailing-newline convention. The combined system's
secondary symmetric CER and WER are 19.7036% and 33.2637%, respectively;
these are distinct evaluation-policy results, not replacements for the primary metrics.

### Statistical evidence

Paired image-level bootstrap resampling stratified by background (10,000
iterations) and two-sided paired sign-flip permutation testing (10,000
iterations) were applied under the frozen protocol.

| Primary CER comparison | Change (percentage points) | 95% bootstrap CI   | Holm-adjusted p |
| ---------------------- | -------------------------: | ------------------ | --------------: |
| Image only vs baseline |                    −6.7370 | [−7.4227, −6.0605] |      ≈ 0.000300 |
| Text only vs baseline  |                    −0.1179 | [−0.1333, −0.1033] |      ≈ 0.000300 |
| Combined vs baseline   |                    −6.8711 | [−7.5578, −6.1928] |      ≈ 0.000300 |

All three primary comparisons rejected their null hypotheses after Holm
correction. The confidence intervals are individual percentile intervals,
not simultaneous intervals. Monte Carlo p-values are not zero.

### Trade-offs and scope

- Exact matches increased from 103 to 297; empty predictions increased from 315 to 368.
- Mean estimated component-sum latency increased from 44.0160 ms to 61.3590 ms (approximately 39.4%); this is not end-to-end application latency.
- Conventional preprocessing did not improve overall pilot CER; bicubic 2× was selected through development screening.
- Background-dependent effects were exploratory; the texture-specific image effect and primary CER interaction were inconclusive.
- H1 and H2 are supported; H3 has exploratory support; H4 was not evaluated; H5 has partial descriptive support.
- Results are limited to this printed Persian text-line dataset and pretrained OCR model. No new OCR model was trained, and external generalization is not established by the single-image demonstration.
- Potential dependencies between images and sign-flip exchangeability assumptions limit statistical interpretation.

### Research traceability

| Milestone                         | Commit    |
| --------------------------------- | --------- |
| Normalization                     | `647b0a7` |
| Pilot preprocessing and upscaling | `44db8b2` |
| Development screening             | `c8ad925` |
| Combined evaluation and ablation  | `00d5d56` |
| Frozen protocol                   | `dcb6655` |
| Held-out runner                   | `9335706` |
| Statistical analysis              | `19d885e` |

## Research Question

How do image preprocessing and Persian-specific text
normalization affect OCR accuracy on Persian text images?

## Motivation

Persian optical character recognition presents several
challenges:

- Right-to-left writing direction
- Connected character structures
- Visually similar letters
- Font and typography variations
- Arabic–Persian Unicode inconsistencies
- Zero-width non-joiner (ZWNJ)
- Image noise and textured backgrounds
- Low-resolution text images

The project investigates these challenges through
controlled and reproducible experiments.

## Research Objectives

- Develop a modular Persian OCR research framework.
- Investigate individual and combined preprocessing methods.
- Establish a quantitative OCR baseline.
- Implement Persian-specific text normalization.
- Evaluate recognition accuracy using CER and WER.
- Analyze recognition errors across image conditions.
- Measure computational performance.
- Establish a reproducible experimental methodology.
- Develop an interactive OCR demonstration.

Comparative evaluation of an alternative OCR engine is
retained as an optional research extension.

## System Architecture

    Persian Text Image
            |
            v
    Dataset and Image Validation
            |
            v
    Configurable Image Preprocessing
            |
            v
    Tesseract OCR Engine
            |
            v
    Raw Recognition Output
            |
            +--------------------------+
            |                          |
            v                          v
    Raw Text Evaluation       Persian Text Normalization
                                       |
                                       v
                              Normalized Text Evaluation

## Dataset

The project uses the IDPL-PFOD dataset for printed
Persian optical character recognition.

| Property                          |           Value |
| --------------------------------- | --------------: |
| Total images                      |          30,138 |
| Image dimensions                  | 700 × 50 pixels |
| Image format                      |            TIFF |
| Font families                     |              11 |
| Annotated font-style combinations |              20 |
| Unique reference texts            |          30,081 |
| Repeated text groups              |              57 |

### Dataset Validation

- Matched image identifiers: 30,138
- Missing images: 0
- Unreadable images: 0
- Unexpected image dimensions: 0
- Original annotations preserved
- Metadata inconsistencies documented

A preliminary manual ground-truth inspection was also
conducted. This does not constitute exhaustive
semantic validation of all reference texts.

### Experimental Partitions

| Subset        | Images | Purpose                 |
| ------------- | -----: | ----------------------- |
| Pilot         |    100 | Exploratory experiments |
| Development   |  1,000 | Configuration selection |
| Held-out Test |  3,000 | Final evaluation        |
| Reserve       | 26,038 | Future experiments      |
| Total         | 30,138 | Complete dataset        |

Dataset partitioning uses:

- Background-based stratification
- Reference-text grouping constraints
- Fixed random seed of 42
- Split integrity validation
- SHA-256 manifest checksums

The four partitions are disjoint.

The held-out test subset is reserved for final evaluation
and must not be used for configuration selection.

Reference-text grouping reduces exact-text overlap under
the implemented grouping policy, but does not guarantee
the absence of all possible semantic or source-level overlap.

## Research Methodology

1. Dataset acquisition, validation, and exploration.
2. Metadata cleaning and reproducible partitioning.
3. Image preprocessing implementation.
4. OCR engine integration and baseline evaluation.
5. Persian-specific text normalization.
6. Controlled preprocessing and normalization experiments.
7. Development-set configuration selection.
8. Final held-out test evaluation.
9. Error analysis and research reporting.
10. Interactive application development.

## Image Preprocessing

The preprocessing subsystem provides 17 configurable
experimental presets.

### Supported Methods

**Image preparation**

- Image loading and validation
- Grayscale conversion
- Histogram and statistical analysis

**Noise reduction**

- Gaussian filtering
- Median filtering
- Bilateral filtering

**Contrast enhancement**

- Global histogram equalization
- Contrast Limited Adaptive Histogram Equalization (CLAHE)

**Image binarization**

- Fixed thresholding
- Otsu thresholding
- Adaptive mean thresholding
- Adaptive Gaussian thresholding

**Morphological processing**

- Erosion
- Dilation
- Opening
- Closing

### Pipeline Implementation

- `src/preprocessing.py`
- `src/pipeline.py`
- `src/presets.py`

The configurable pipeline supports raw and grayscale
baselines, individual methods, and combined
preprocessing configurations.

The complete pilot preprocessing experiment generated
1,700 image-pipeline observations from 100 images.

All reported pipeline integrity checks passed.

Image statistics alone are not considered evidence
of improved OCR recognition accuracy.

### Bicubic upscaling

`src/resizing.py` supports scale factors 1, 2 and 3 using OpenCV bicubic
interpolation for upscaling. This operation is separate from the 17 conventional presets.
The selected 2× configuration outperformed 3× on development CER with PSM 7.

## Persian Text Normalization

Implemented in `src/normalization.py` and `src/normalization_presets.py`.
Fourteen presets support NFC, Arabic–Persian character mapping, digit conversion,
and configurable handling of diacritics, whitespace, ZWNJ, tatweel and directional marks.
The selected N11 policy applies NFC, character mapping and Persian digit conversion
while preserving ZWNJ and the other optional text features. It does not perform
semantic correction. Raw, prediction-only and symmetric scores are kept separate.

## Persian OCR Engine

The OCR subsystem integrates Tesseract through a modular
Python recognition interface.

### Implemented Features

- Persian recognition using the `fas` language model
- Configurable OCR Engine Mode (OEM)
- Configurable Page Segmentation Mode (PSM)
- Raw Unicode text preservation
- OCR latency measurement
- Character Error Rate (CER)
- Word Error Rate (WER)
- Character and word error decomposition
- Background, font, and font-size analysis
- Dataset manifest and model checksum verification
- Model directory paths containing spaces
- Temporary OCR runtime configuration
- Exception-safe restoration of runtime settings

### OCR Implementation

- `src/ocr.py`
- `src/metrics.py`

The OCR engine operates locally on the CPU.

No GPU acceleration is required for the implemented
Tesseract baseline.

## Preliminary Research Results

### Pilot OCR Baseline

The baseline experiment evaluated all 100 pilot images
using three page segmentation modes.

| PSM | Corpus CER | Corpus WER | Mean OCR latency |
| --- | ---------: | ---------: | ---------------: |
| 6   |   27.4054% |   59.6667% |       45.9611 ms |
| 7   |   28.6935% |   57.4667% |       44.0500 ms |
| 13  |   84.2403% |   97.8667% |       57.2954 ms |

Recognition settings:

- Language: Persian (`fas`)
- OEM: 1
- External preprocessing: P00_raw
- Persian-specific text normalization: Disabled
- Timed repetitions per image-mode condition: 3
- Warm-up repetitions: 1

### Experimental Summary

- Evaluated pilot images: 100
- Image-mode observations: 300
- Timed OCR executions: 900
- Warm-up executions: 300
- Consistent predictions: 300/300
- Pilot manifest checksum verification: Passed
- Persian model checksum verification: Passed

### Background-Level CER

| Background | Images |    PSM 6 |    PSM 7 |   PSM 13 |
| ---------- | -----: | -------: | -------: | -------: |
| Plain      |     50 | 18.8101% | 17.3292% | 79.1894% |
| Noisy      |     40 | 33.6902% | 38.6417% | 88.7588% |
| Texture    |     10 | 45.9740% | 46.8831% | 91.9481% |

### Preliminary Findings

- PSM 6 achieved the lowest corpus CER.
- PSM 7 achieved the lowest corpus WER.
- Recognition performance varied across background groups.
- Character deletions were the dominant character-level
  error category.
- Larger annotated font sizes were generally associated
  with lower recognition error rates.
- All 300 image-mode conditions produced consistent
  predictions across their three timed repetitions.

### Research Limitations

These results represent exploratory pilot performance
without external image preprocessing or Persian-specific
text normalization.

They do not represent final held-out test performance.

Background, font, font size, distortion, and blur effects
may be confounded.

No causal relationship or statistical significance is
established by the preliminary subgroup comparisons.

The final recognition configuration was subsequently selected using the
development subset; see Final Held-out Results.

## Evaluation Metrics

| Metric                | Description                                       |
| --------------------- | ------------------------------------------------- |
| CER                   | Character Error Rate                              |
| WER                   | Word Error Rate                                   |
| Corpus CER / WER      | Aggregate edit errors divided by reference length |
| Macro CER / WER       | Mean image-level error rates                      |
| Exact match rate      | Proportion of exactly matched predictions         |
| Empty prediction rate | Proportion of whitespace-only or empty outputs    |
| Latency               | Measured preprocessing or OCR execution time      |

Corpus CER is the primary configuration selection and held-out evaluation metric.

Corpus WER, recognition latency, exact matches,
and empty predictions are complementary metrics.

Raw and normalized recognition results are reported separately.

## Technology Stack

| Technology                    | Purpose                                 |
| ----------------------------- | --------------------------------------- |
| Python                        | Core programming language               |
| OpenCV                        | Computer vision and image preprocessing |
| NumPy                         | Numerical computations                  |
| Pillow                        | Image manipulation                      |
| Tesseract OCR                 | Persian text recognition engine         |
| Pytesseract                   | Python interface to Tesseract           |
| Pandas                        | Dataset and result management           |
| Matplotlib                    | Scientific visualization                |
| JiWER                         | OCR error measurement                   |
| Pytest                        | Automated testing                       |
| Jupyter                       | Experimental analysis                   |
| Git                           | Version control                         |
| Streamlit                     | Interactive local interface             |
| PyArrow                       | Application dependency                  |
| Arabic Reshaper / Python BiDi | Original demo image rendering fallback  |

## Tested Environment

| Component        | Version        |
| ---------------- | -------------- |
| Operating system | Windows 10     |
| Python           | 3.12.2         |
| Tesseract OCR    | 5.5.3.20260724 |
| Pytesseract      | 0.3.13         |
| Leptonica        | 1.87.0         |
| Execution device | CPU            |
| Streamlit        | 1.68.0         |
| PyArrow          | 26.0.1         |
| Arabic Reshaper  | 3.1.0          |
| Python BiDi      | 0.6.12         |

Python dependencies are recorded in `requirements.txt`.

Automated CI passed on Ubuntu 24.04 with Python 3.12.2. Real OCR,
GUI acceptance, and clean-environment reproduction were verified on Windows.
Real OCR on Linux and macOS compatibility remain unverified.

## Installation

### Clone the repository

    git clone https://github.com/Amirgz-83/persian-vision-ocr.git
    cd persian-vision-ocr

### Create a virtual environment

    python -m venv .venv

### Activate on Windows CMD

    .venv\Scripts\activate.bat

### Activate on Linux or macOS

    source .venv/bin/activate

Linux dependency installation and automated tests were verified in GitHub
Actions. macOS setup and real Linux OCR have not been validated. On Linux,
OpenCV may require system libraries (see the CI workflow).

### Install Python dependencies

    python -m pip install -r requirements.txt

### Verify the Python environment

    python check_environment.py
    python -m pip check

### Install the external OCR engine

Install Tesseract OCR 5.x and its Persian language
model, `fas.traineddata`.

Tesseract is an external dependency and is not
installed by `pip install pytesseract`.

Official installation documentation:

https://tesseract-ocr.github.io/tessdoc/Installation.html

### Configure local paths

Copy `configs/config.example.json` to
`configs/local_config.json` if a local configuration
does not already exist.

Configure the dataset, model, result, Tesseract
executable, and tessdata directory paths according
to the local environment.

OCR-specific configuration keys:

- `tesseract_path`
- `tessdata_path`

Preserve existing configuration values when updating
an existing local configuration.

The local configuration file is excluded from
version control. On Linux, explicitly configure the installed tessdata directory
if it is not beside the executable. See [REPRODUCIBILITY.md](REPRODUCIBILITY.md)
for installation validation, troubleshooting and evidence boundaries.

## Data Preparation

Download IDPL-PFOD from its original repository:

https://github.com/FtmsdtHosseini/IDPL-PFOD

Extract it under the configured raw data directory.

For the default project-relative data configuration:

    data/raw/IDPL-PFOD/

Run the following commands from the project root:

    python -m scripts.inspect_dataset
    python -m scripts.inspect_annotations
    python -m scripts.validate_dataset
    python -m scripts.analyze_dataset
    python -m scripts.clean_dataset
    python -m scripts.create_splits

For an existing experimental dataset, do not overwrite
frozen split manifests without a documented reason.

## Reproduce Experiments

### Image preprocessing experiments

    python -m scripts.analyze_images
    python -m scripts.compare_filters
    python -m scripts.compare_contrast
    python -m scripts.compare_thresholds
    python -m scripts.compare_morphology
    python -m scripts.evaluate_pipeline

### OCR experiments

    python -m scripts.first_ocr
    python -m scripts.compare_psm
    python -m scripts.evaluate_baseline

### OCR portability verification

    python -m scripts.verify_ocr_portability

The baseline experiment verifies the expected pilot
manifest and Persian language model SHA-256 checksums.

A different dataset manifest or trained-data file
constitutes a different experimental configuration.

The exact upstream revision of the installed Persian
trained-data file has not yet been independently verified.

### Normalization, comparative evaluation and statistical analysis

Run in the following dependency order, using the original dataset, matching
model and frozen manifests. Preserve existing experimental artifacts before
rerunning scripts; use a separate results directory for reproduction and do
not overwrite the original held-out archive.

```bash
python -m scripts.analyze_unicode
python -m scripts.evaluate_normalization
python -m scripts.evaluate_preprocessing_ocr
python -m scripts.evaluate_upscaling
python -m scripts.evaluate_development
python -m scripts.evaluate_combined
python -m scripts.evaluate_ablation
python -m scripts.evaluate_final_test --validate-only
python -m scripts.evaluate_final_test
python -m scripts.analyze_final_statistics
```

The frozen protocol is `configs/final_experiment.json` (commit `dcb6655`).

| Integrity artifact  | SHA-256                                                            |
| ------------------- | ------------------------------------------------------------------ |
| Frozen protocol     | `6cda9630729276f783c346038b6881c04c35cb04bdfe6163cc198a6be79854a6` |
| Test manifest       | `782c702901cd8198cc4b60edf3e847a30dd9bd600cd7e68d15c0dd9157ed4201` |
| Persian traineddata | `db1c0a91208aff00d3cf1ed2c1d23f76419afd5f024688b4f71adc3f2ce4a505` |

The validation-only command checks protocol and engine configuration; full
execution checks the manifests and coverage. Checkpoint creation was exercised;
interrupted-run recovery has not been independently demonstrated. A clean
Python environment on the original Windows machine reproduced the tests and
selected OCR/application checks, not the full held-out experiment. For exact
historical source provenance, use tag `v0.7.0`; the later software refactor
changes source hashes without changing the frozen protocol. The protocol must
not be retuned using the reported test results.

## Repository Structure

    persian-vision-ocr/
    |
    |-- app.py
    |-- .streamlit/
    |   `-- config.toml
    |-- assets/
    |   |-- demo/
    |   `-- screenshots/
    |-- configs/
    |   |-- config.example.json
    |   `-- final_experiment.json
    |
    |-- scripts/
    |   |-- benchmark_application.py
    |   |-- create_demo_image.py
    |   `-- Other research and validation scripts
    |
    |-- src/
    |   |-- __init__.py
    |   |-- config.py
    |   |-- dataset.py
    |   |-- metadata.py
    |   |-- splitting.py
    |   |-- preprocessing.py
    |   |-- pipeline.py
    |   |-- presets.py
    |   |-- ocr.py
    |   |-- metrics.py
    |   |-- normalization.py
    |   |-- normalization_presets.py
    |   |-- resizing.py
    |   `-- application.py
    |
    |-- tests/
    |   |-- test_metadata.py
    |   |-- test_splitting.py
    |   |-- test_preprocessing.py
    |   |-- test_pipeline.py
    |   |-- test_metrics.py
    |   |-- test_ocr.py
    |   |-- test_normalization.py
    |   |-- test_resizing.py
    |   |-- test_application.py
    |   |-- test_config.py
    |   |-- test_dataset.py
    |   |-- test_preprocessing_edge_cases.py
    |   |-- test_splitting_edge_cases.py
    |   `-- test_final_statistics.py
    |
    |-- .github/workflows/ci.yml
    |-- CONTRIBUTING.md
    |-- CITATION.cff
    |-- REPRODUCIBILITY.md
    |-- .gitignore
    |-- check_environment.py
    |-- requirements.txt
    |-- PROJECT_CHECKLIST.md
    |-- PROJECT_GOVERNANCE.md
    |-- CHANGELOG.md
    |-- README.md
    `-- LICENSE

Raw datasets, private configuration files, trained
models, and local experimental outputs are maintained
separately from the public source repository.

The repository structure focuses on version-controlled
source code, automated tests, research scripts,
configuration templates, and project documentation.

## Software Testing

The latest verified automated test suite contains
485 passing tests.

### Test Coverage Areas

- Dataset metadata validation
- Reproducible dataset splitting
- Image loading and validation
- Image preprocessing algorithms
- Preprocessing pipeline integration
- Configuration serialization and reconstruction
- OCR evaluation metrics
- OCR configuration
- Grayscale and color image recognition
- BGR-to-RGB conversion
- Model directory portability
- Runtime environment restoration
- Exception-safe error handling
- Persian Unicode normalization and presets
- Bicubic image resizing
- Application service orchestration, validation and serialization (55 tests)
- Configuration and dataset loading (20 additional tests)
- Preprocessing and splitting edge cases (21 additional tests)
- Statistical calculation validation (19 additional tests)

### Run Tests

    python -m pytest tests -q

### Latest Verified Results

| Metric | Development environment | Clean Windows environment |
| --- | ---: | ---: |
| Passing tests | 485 | 485 |
| Failed tests | 0 | 0 |
| Core statement coverage (`src`) | 97.15% | 96.88% |
| Uncovered core statements | 21 / 737 | 23 / 737 |
| Dependency consistency | Passed | Passed |

The development run including the statistical script passed 485 tests in 5.13 s;
combined statement coverage was 87.50% (882/1,008), including 61.25% (166/271)
for `scripts/analyze_final_statistics.py`. The independent core-coverage run
passed in 6.59 s. Coverage is statement coverage, not branch coverage or a
whole-repository measure. Streamlit acceptance was manual.

The first GitHub Actions run succeeded at commit `21ba38d` (78 s); the workflow
requires at least 95% core statement coverage. The exact Linux coverage was
not recorded here. A December 2026 audit with pip-audit 2.10.1 reported no known
vulnerabilities in the requirements or installed Python environment at audit time.
This is not a guarantee of security or an audit of the native OCR engine.

### Real-Engine Validation

Windows tests verified executable and model directory paths containing spaces,
matching Persian model SHA-256, and identical nonempty predictions on pilot
image 21969. The independent Python installation reproduced the baseline and
research predictions and metrics on that image. It also reproduced the original
demo's successful raw-image recognition and known empty prediction with 2×
upscaling. TXT and JSON exports were checked. These checks do not establish
full-dataset equivalence or real-engine portability to Linux/macOS.

## Reproducibility

The project currently implements:

- Version-controlled source code
- Recorded Python dependencies
- Deterministic experimental partitioning
- Dataset manifest checksum verification
- Persian model checksum verification
- Explicit preprocessing configurations
- Recorded OCR parameters
- Repeated latency measurements
- Quantitative evaluation metrics
- Experimental integrity checks
- Automated software tests and Linux CI
- Clean Windows environment installation and real-engine smoke tests
- Recorded dependency audit and reproducibility limitations

The experimental protocol separates exploratory
pilot analysis from development-set selection
and held-out test evaluation.

## Research Progress

| Research stage                              | Status    |
| ------------------------------------------- | --------- |
| Research planning                           | Completed |
| Development environment                     | Completed |
| Version control infrastructure              | Completed |
| Dataset preparation and EDA                 | Completed |
| Image preprocessing                         | Completed |
| Tesseract OCR integration                   | Completed |
| Pilot OCR baseline                          | Completed |
| Preliminary recognition error analysis      | Completed |
| Persian text normalization                  | Completed |
| Comparative preprocessing evaluation        | Completed |
| Development-set configuration selection     | Completed |
| Final held-out test evaluation              | Completed |
| Final statistical analysis                  | Completed |
| Interactive application                     | Completed |
| Application service benchmark               | Completed |
| Academic demonstration and failure analysis | Completed |
| Additional software quality validation      | Completed |
| Final research documentation                | Prepared  |
| Academic portfolio preparation              | Prepared  |

See [PROJECT_CHECKLIST.md](PROJECT_CHECKLIST.md)
for the detailed project roadmap.

## Academic Context

This project is being developed as part of the
Artificial Intelligence and Expert Systems course.

It is also intended as an academic portfolio project
demonstrating practical research and engineering skills
in computer vision, natural language processing,
machine learning evaluation, and reproducible
experimental methodology.

The reported experimental study is complete; the academic deliverables and
release review are tracked separately. This project is not a peer-reviewed publication.

## Documentation

### Repository Documentation

- [Project Roadmap](PROJECT_CHECKLIST.md)
- [Project Governance](PROJECT_GOVERNANCE.md)
- [Version History](CHANGELOG.md)
- [Reproducibility and validation](REPRODUCIBILITY.md)
- [Contribution guide](CONTRIBUTING.md)
- [Software citation metadata](CITATION.cff)
- [Source Code License](LICENSE)

The project governance document defines development,
research integrity, version control, documentation,
and academic portfolio standards.

### Research Documentation

Research documentation is maintained in a separate
structured Google Drive workspace.

**Research documentation:** [Google Drive — Persian Vision OCR](https://drive.google.com/drive/folders/1HO2EiPoUv0v2xOoynXANviu9GTj3ZK4J?usp=drive_link)

The folder contains the academic documentation and supporting evidence. Access
is subject to the owner’s sharing permissions. The GitHub repository is the
authoritative source for code and version history. Final academic documents
should link back to this repository and the relevant released version.

Current documentation areas include:

- Dataset description and licensing
- Dataset integrity and exploratory data analysis
- Metadata cleaning and experimental partitioning
- Image preprocessing architecture
- OCR environment and runtime portability
- Preliminary PSM evaluation
- Pilot OCR baseline evaluation
- Recognition error analysis
- Persian normalization, pilot upscaling and development screening
- Combined evaluation and factorial ablation
- Frozen held-out evaluation and final statistical analysis
- Application architecture and performance benchmark
- Original demonstration and exploratory failure analysis

English technical and research documentation,
Persian academic reporting, and presentation
materials are maintained as distinct deliverables.

Public research documentation links will be added
after verification and licensing review.

## Author

**Amirhossein Goudarzi**

Research interests related to this project:

- Artificial Intelligence
- Computer Vision
- Natural Language Processing
- Machine Learning
- Applied Deep Learning

## Dataset Attribution

IDPL-PFOD was introduced by Hosseini et al. (2021).

Dataset repository:

https://github.com/FtmsdtHosseini/IDPL-PFOD

Original research paper:

https://aclanthology.org/2021.nsurl-1.4/

The original dataset is not redistributed through
this repository.

No explicit dataset redistribution license was
identified during the project licensing review.

## Citation

For citation metadata, see [CITATION.cff](CITATION.cff). Cite the actual software
version used, and cite the original IDPL-PFOD paper for the dataset. The historical
research milestone is v0.7.0; this software version is v1.0.0.

## License

The project's original source code is licensed
under the MIT License.

See [LICENSE](LICENSE) for details.

Third-party datasets, pretrained models, and external
libraries remain subject to their respective licenses.

Copyright (c) 2026 Amirhossein Goudarzi.
