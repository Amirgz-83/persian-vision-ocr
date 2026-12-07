# Persian Vision OCR

### A Comparative Study of Image Preprocessing and Persian-Specific Text Normalization for Optical Character Recognition

![Python](https://img.shields.io/badge/Python-3.12-blue)
![Computer Vision](https://img.shields.io/badge/Computer%20Vision-OpenCV-green)
![NLP](https://img.shields.io/badge/NLP-Persian-orange)
![OCR](https://img.shields.io/badge/OCR-Tesseract-red)
![Local Tests](https://img.shields.io/badge/Local%20Tests-187%20Passed-brightgreen)
![License](https://img.shields.io/badge/License-MIT-blue)
![Status](https://img.shields.io/badge/Status-In%20Development-yellow)

## Overview

Persian Vision OCR is an academic research project investigating
the effects of image preprocessing and Persian-specific text
normalization on optical character recognition performance.

The project combines computer vision, OCR, natural language
processing, quantitative evaluation, and reproducible
experimental methodology.

The current implementation includes a validated dataset
processing pipeline, 17 configurable image preprocessing
presets, a modular Tesseract OCR interface, and quantitative
recognition evaluation.

The project is under active development. Final held-out
test results are not yet available.

## Current Research Milestones

| Milestone                          | Verified result |
| ---------------------------------- | --------------: |
| Validated Persian text images      |          30,138 |
| Experimental dataset partitions    |               4 |
| Configurable preprocessing presets |              17 |
| Pilot preprocessing observations   |           1,700 |
| Full pilot OCR observations        |             300 |
| Preliminary PSM observations       |              18 |
| Passing automated tests            |             187 |

The preprocessing and OCR observations represent experimental
conditions rather than independent dataset images.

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
                                      (Planned)
                                       |
                                       v
                              Normalized Text Evaluation
                                       (Planned)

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

The final recognition configuration will be selected
using the development subset.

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

Corpus CER is the proposed primary configuration
selection metric.

Corpus WER, recognition latency, exact matches,
and empty predictions are complementary metrics.

Raw and normalized recognition results will be
reported separately.

## Technology Stack

| Technology    | Purpose                                 |
| ------------- | --------------------------------------- |
| Python        | Core programming language               |
| OpenCV        | Computer vision and image preprocessing |
| NumPy         | Numerical computations                  |
| Pillow        | Image manipulation                      |
| Tesseract OCR | Persian text recognition engine         |
| Pytesseract   | Python interface to Tesseract           |
| Pandas        | Dataset and result management           |
| Matplotlib    | Scientific visualization                |
| JiWER         | OCR error measurement                   |
| Pytest        | Automated testing                       |
| Jupyter       | Experimental analysis                   |
| Git           | Version control                         |

## Tested Environment

| Component        | Version        |
| ---------------- | -------------- |
| Operating system | Windows 10     |
| Python           | 3.12.2         |
| Tesseract OCR    | 5.5.3.20260724 |
| Pytesseract      | 0.3.13         |
| Leptonica        | 1.87.0         |
| Execution device | CPU            |

Python dependencies are recorded in `requirements.txt`.

Cross-platform compatibility has not yet been
independently verified.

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

The Linux and macOS instructions are provided as
standard environment setup guidance and have not
been validated for this project.

### Install Python dependencies

    python -m pip install -r requirements.txt

### Verify the Python environment

    python check_environment.py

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
version control.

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

## Repository Structure

    persian-vision-ocr/
    |
    |-- configs/
    |   `-- config.example.json
    |
    |-- scripts/
    |   `-- Research and validation scripts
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
    |   `-- metrics.py
    |
    |-- tests/
    |   |-- test_metadata.py
    |   |-- test_splitting.py
    |   |-- test_preprocessing.py
    |   |-- test_pipeline.py
    |   |-- test_metrics.py
    |   `-- test_ocr.py
    |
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
187 passing tests.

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

### Run Tests

    python -m pytest tests -q

### Latest Verified Results

| Metric               |       Result |
| -------------------- | -----------: |
| Total tests          |          187 |
| Passed tests         |          187 |
| Failed tests         |            0 |
| Pass rate            |         100% |
| Local execution time | 1.03 seconds |

Passing automated tests do not imply complete code
coverage or perfect recognition accuracy.

Code coverage measurement and continuous integration
remain planned software quality tasks.

### Real-Engine Validation

The OCR integration has also been validated through
actual Persian text recognition experiments.

A real-engine portability experiment confirmed
successful recognition using a language model
directory path containing spaces.

The tested recognition output remained unchanged.

Executable paths containing spaces and other
operating systems remain unverified.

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
- Automated software tests

The experimental protocol separates exploratory
pilot analysis from development-set selection
and held-out test evaluation.

## Research Progress

| Research stage                          | Status      |
| --------------------------------------- | ----------- |
| Research planning                       | In progress |
| Development environment                 | Completed   |
| Version control infrastructure          | Completed   |
| Dataset preparation and EDA             | Completed   |
| Image preprocessing                     | Completed   |
| Tesseract OCR integration               | Completed   |
| Pilot OCR baseline                      | Completed   |
| Preliminary recognition error analysis  | Completed   |
| Persian text normalization              | Planned     |
| Comparative preprocessing evaluation    | Planned     |
| Development-set configuration selection | Planned     |
| Final held-out test evaluation          | Planned     |
| Interactive application                 | Planned     |
| Additional software quality validation  | Planned     |
| Final research documentation            | Planned     |
| Academic portfolio preparation          | Ongoing     |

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

The research is ongoing and has not been presented
as a peer-reviewed publication.

## Documentation

### Repository Documentation

- [Project Roadmap](PROJECT_CHECKLIST.md)
- [Project Governance](PROJECT_GOVERNANCE.md)
- [Version History](CHANGELOG.md)
- [Source Code License](LICENSE)

The project governance document defines development,
research integrity, version control, documentation,
and academic portfolio standards.

### Research Documentation

Research documentation is maintained in a separate
structured Google Drive workspace.

Current documentation areas include:

- Dataset description and licensing
- Dataset integrity and exploratory data analysis
- Metadata cleaning and experimental partitioning
- Image preprocessing architecture
- OCR environment and runtime portability
- Preliminary PSM evaluation
- Pilot OCR baseline evaluation
- Recognition error analysis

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

## License

The project's original source code is licensed
under the MIT License.

See [LICENSE](LICENSE) for details.

Third-party datasets, pretrained models, and external
libraries remain subject to their respective licenses.

Copyright (c) 2026 Amirhossein Goudarzi.
