# Persian Vision OCR

### A Comparative Study of Image Preprocessing and Persian-Specific Text Normalization for Optical Character Recognition

![Python](https://img.shields.io/badge/Python-3.12-blue)
![Computer Vision](https://img.shields.io/badge/Computer%20Vision-OpenCV-green)
![NLP](https://img.shields.io/badge/NLP-Persian-orange)
![OCR](https://img.shields.io/badge/OCR-Tesseract-red)
![Status](https://img.shields.io/badge/Status-In%20Development-yellow)

## Overview

Persian Vision OCR is an academic research-oriented
project focused on extracting Persian text from images
using computer vision, optical character recognition,
and natural language processing techniques.

The project investigates how image preprocessing and
Persian-specific text normalization influence OCR
performance under different image conditions.

## Research Question

How do image preprocessing and Persian-specific text
normalization affect the accuracy of OCR systems on
Persian text images?

## Motivation

Persian optical character recognition presents several
challenges due to the characteristics of the Persian
writing system:

- Right-to-left writing direction
- Connected characters
- Visually similar letters
- Font and typography variations
- Persian and Arabic Unicode inconsistencies
- Zero-width non-joiner (ZWNJ)
- Image noise and low-resolution documents

This project aims to investigate these challenges
through systematic and reproducible experiments.

## Research Objectives

- Develop a Persian OCR pipeline.
- Investigate image preprocessing techniques.
- Compare OCR recognition approaches.
- Implement Persian-specific text normalization.
- Evaluate recognition accuracy quantitatively.
- Analyze common recognition errors.
- Establish a reproducible experimental framework.
- Develop an interactive demonstration.

## Proposed Methodology

1. Dataset collection and exploration
2. Image preprocessing
3. Baseline OCR implementation
4. Alternative OCR model evaluation
5. Persian text normalization
6. Quantitative performance evaluation
7. Comparative experiments and error analysis
8. Interactive application development

## Evaluation Metrics

| Metric  | Description                           |
| ------- | ------------------------------------- |
| CER     | Character Error Rate                  |
| WER     | Word Error Rate                       |
| Latency | Image processing and recognition time |

## Technology Stack

| Technology    | Purpose                                 |
| ------------- | --------------------------------------- |
| Python        | Core programming language               |
| OpenCV        | Computer vision and image preprocessing |
| NumPy         | Numerical computations                  |
| Pillow        | Image manipulation                      |
| Tesseract OCR | Proposed baseline OCR engine            |
| PyTesseract   | Python interface to Tesseract           |
| Pandas        | Dataset and result management           |
| Matplotlib    | Scientific visualization                |
| JiWER         | OCR error measurement                   |
| Pytest        | Automated testing                       |
| Jupyter       | Experimental analysis                   |
| Git           | Version control                         |

## Installation

Python 3.12 is currently used for local development.

### Create a virtual environment

```bash
python -m venv .venv
```

### Activate the environment on Windows

```cmd
.venv\Scripts\activate.bat
```

### Activate the environment on Linux or macOS

```bash
source .venv/bin/activate
```

### Install Python dependencies

```bash
python -m pip install -r requirements.txt
```

### Verify the environment

```bash
python check_environment.py
```

The current dependency snapshot was generated on
Windows 10. Cross-platform compatibility has not
yet been verified.

The external Tesseract OCR engine and Persian
language data will be configured in a later
development phase.

## Current Development Status

- [x] Research topic selection
- [x] Development environment setup
- [x] Python dependency installation
- [x] Environment verification
- [ ] Dataset preparation
- [ ] Image preprocessing pipeline
- [ ] Baseline OCR implementation
- [ ] Alternative OCR model evaluation
- [ ] Persian text normalization
- [ ] Experimental evaluation
- [ ] Error analysis
- [ ] Interactive application
- [ ] Automated testing
- [ ] Final research documentation

## Reproducibility

The project aims to provide:

- Version-controlled source code
- Documented experimental configurations
- Reproducible evaluation procedures
- Recorded software dependencies
- Transparent reporting of results and limitations

## Research Results

Experimental results are not yet available.

Quantitative findings, evaluation tables, and
visualizations will be added after the experimental
phase.

## Academic Context

This project is being developed as part of the
Artificial Intelligence and Expert Systems course.

It is also intended to serve as an academic portfolio
project demonstrating practical skills in computer
vision, natural language processing, machine
learning evaluation, and research methodology.

## Author

**Amirhossein Goudarzi**

Research interests related to this project:

- Artificial Intelligence
- Computer Vision
- Natural Language Processing
- Machine Learning
- Applied Deep Learning

## Documentation

Research reports, technical documentation, and
academic presentation materials will be maintained
separately in Google Drive.

Public documentation links will be provided when
the corresponding materials are ready.

## License

This project's original source code is licensed under
the MIT License.

See the [LICENSE](LICENSE) file for details.

Third-party datasets, pretrained models, and external
libraries remain subject to their respective licenses.

Copyright (c) 2026 Amirhossein Goudarzi.

## Dataset

This project uses the IDPL-PFOD dataset for
printed Persian optical character recognition.

- Total images: 30,138
- Image dimensions: 700 x 50 pixels
- Image format: TIFF
- Font families: 11
- Font-style combinations: 20

### Dataset Validation

- Matched image identifiers: 30,138
- Missing images: 0
- Unreadable images: 0
- Unexpected image dimensions: 0
- Unique reference texts: 30,081
- Repeated text groups: 57

### Experimental Splits

| Subset        | Samples |
| ------------- | ------: |
| Pilot         |     100 |
| Development   |   1,000 |
| Held-out Test |   3,000 |
| Reserve       |  26,038 |

Dataset splitting uses background-based
stratification, text-group constraints,
and a fixed random seed of 42.

## Data Preparation

Configure the local data directory by copying
`configs/config.example.json` to
`configs/local_config.json`.

Set the paths according to your local environment.

Download the dataset from its official repository
and extract it under the configured data directory:

    data/raw/IDPL-PFOD/

Run the following commands from the project root:

    python -m scripts.inspect_dataset
    python -m scripts.inspect_annotations
    python -m scripts.validate_dataset
    python -m scripts.analyze_dataset
    python -m scripts.clean_dataset
    python -m scripts.create_splits

## Automated Testing

    python -m pytest tests -v

Current test status: 15 tests passed.

## Research Progress

- Environment setup: Completed
- Version control setup: Completed
- Dataset acquisition: Completed
- Dataset integrity validation: Completed
- Exploratory data analysis: Completed
- Metadata cleaning: Completed
- Dataset splitting: Completed
- Preliminary ground-truth inspection: Completed
- Image preprocessing: Upcoming

## Dataset Attribution and Licensing

IDPL-PFOD was introduced by Hosseini et al. (2021).

Dataset repository:
https://github.com/FtmsdtHosseini/IDPL-PFOD

Research paper:
https://aclanthology.org/2021.nsurl-1.4/

The original dataset is not redistributed
through this repository.

The MIT license applies to the original project
source code, not to third-party datasets.

No explicit dataset redistribution license
was identified during the repository review.

## Image Preprocessing

The project implements a modular and configurable
image preprocessing subsystem for Persian OCR.

### Supported Methods

- Grayscale conversion
- Image histogram and statistical analysis
- Gaussian filtering
- Median filtering
- Bilateral filtering
- Global Histogram Equalization
- CLAHE
- Fixed thresholding
- Otsu thresholding
- Adaptive mean thresholding
- Adaptive Gaussian thresholding
- Morphological erosion, dilation, opening and closing

### Preprocessing Pipeline

The preprocessing subsystem provides 17 experimental
presets, including raw and grayscale baselines,
independent algorithms and combined configurations.

Pipeline modules:

- `src/preprocessing.py`
- `src/pipeline.py`
- `src/presets.py`

### Pilot Evaluation

The pipeline was evaluated using 100 pilot images
and 17 preprocessing configurations.

A total of 1,700 image-pipeline observations
were generated.

All reported pipeline integrity checks passed.

### Reproduce Preprocessing Experiments

    python -m scripts.analyze_images
    python -m scripts.compare_filters
    python -m scripts.compare_contrast
    python -m scripts.compare_thresholds
    python -m scripts.compare_morphology
    python -m scripts.evaluate_pipeline

### Scientific Considerations

Preprocessing effectiveness will be evaluated
using character error rate (CER), word error
rate (WER), and computational performance.

Image statistics alone are not considered
evidence of improved OCR accuracy.

The held-out test subset is reserved
for final evaluation.
