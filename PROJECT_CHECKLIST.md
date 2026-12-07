# Persian Vision OCR — Project Roadmap

**Author:** Amirhossein Goudarzi
**Project Type:** Academic Research and Portfolio
**Project Status:** In Development

## Phase 00 — Research Planning

- [x] Define the research topic
- [x] Define academic and portfolio objectives
- [x] Define the research question
- [ ] Finalize the research hypotheses
- [ ] Finalize the research proposal

## Phase 01 — Environment Setup

- [x] Verify system requirements
- [x] Configure Python 3.12
- [x] Configure Visual Studio Code
- [x] Install and verify Git
- [x] Create a virtual environment
- [x] Install core Python dependencies
- [x] Verify the development environment
- [x] Record installed dependencies

## Phase 02 — Version Control

- [x] Initialize a local Git repository
- [x] Configure .gitignore
- [x] Create the project directory structure
- [x] Verify academic author identity
- [x] Finalize the initial README
- [x] Create the project roadmap
- [x] Select an open-source license
- [x] Create the initial commit
- [x] Create a GitHub repository
- [x] Configure secure GitHub authentication
- [x] Push the initial project version
- [x] Verify the public repository
- [x] Add relevant repository topics

## Phase 03 — Dataset Preparation & EDA

- [x] Research Persian OCR datasets
- [x] Select IDPL-PFOD dataset
- [x] Obtain original research paper
- [x] Configure external data storage
- [x] Download and extract dataset
- [x] Inspect dataset structure
- [x] Inspect annotation CSV
- [x] Implement reusable dataset loader
- [x] Validate image-to-annotation matching
- [x] Validate image readability and dimensions
- [x] Analyze repeated ground-truth texts
- [x] Perform exploratory data analysis
- [x] Generate eight scientific figures
- [x] Export statistical reports
- [x] Identify metadata inconsistencies
- [x] Implement metadata cleaning
- [x] Preserve original annotations
- [x] Implement group-based stratified splitting
- [x] Prevent text-group overlap
- [x] Verify split reproducibility
- [x] Generate experimental split manifests
- [x] Implement 15 automated unit tests
- [x] Perform preliminary ground-truth review
- [x] Review dataset licensing status
- [x] Complete research documentation
- [x] Commit and push Phase 03 changes

## Phase 04 — Image Preprocessing

- [x] Implement image loading
- [x] Implement image validation
- [x] Implement grayscale conversion
- [x] Implement histogram analysis
- [x] Implement statistical image analysis
- [x] Analyze color-channel characteristics
- [x] Implement Gaussian filtering
- [x] Implement median filtering
- [x] Implement bilateral filtering
- [x] Conduct comparative filtering experiments
- [x] Implement Histogram Equalization
- [x] Implement CLAHE
- [x] Conduct contrast enhancement experiments
- [x] Implement fixed thresholding
- [x] Implement Otsu thresholding
- [x] Implement adaptive thresholding
- [x] Conduct binarization experiments
- [x] Implement morphological operations
- [x] Conduct morphology experiments
- [x] Implement configurable preprocessing pipeline
- [x] Define 17 experimental presets
- [x] Complete pipeline integration testing
- [x] Evaluate 100 pilot images
- [x] Generate 1,700 experimental observations
- [x] Validate pipeline integrity
- [x] Verify JSON configuration round-trip
- [x] Record dataset split checksums
- [x] Complete research documentation
- [x] Commit and push Phase 04 changes


## Phase 05 — OCR Models & Persian Text Recognition

- [x] Install Tesseract OCR
- [x] Install Persian language model
- [x] Verify OCR engine installation
- [x] Establish Python integration
- [x] Record Persian model SHA-256
- [x] Perform first Persian OCR recognition
- [x] Implement CER and WER metrics
- [x] Implement evaluation unit tests
- [x] Implement modular OCR interface
- [x] Implement OCR configuration management
- [x] Compare PSM 6, 7 and 13
- [x] Evaluate full 100-image pilot subset
- [x] Generate 300 baseline observations
- [x] Analyze character and word errors
- [x] Analyze background-level performance
- [x] Analyze font and font-size performance
- [x] Analyze distortion and blur
- [x] Analyze empty predictions
- [x] Perform paired PSM comparison
- [x] Validate metric integrity
- [x] Remove machine-specific source paths
- [x] Verify tessdata path portability
- [x] Verify runtime environment restoration
- [x] Complete final automated validation (187 tests)
- [x] Complete research documentation
- [ ] Commit and push Phase 05 changes

### Optional OCR Model Extension

- [ ] Select an alternative OCR model
- [ ] Implement alternative OCR inference
- [ ] Compare OCR model performance


## Phase 06 — Persian NLP

- [ ] Implement Unicode normalization
- [ ] Normalize Arabic and Persian characters
- [ ] Handle whitespace inconsistencies
- [ ] Handle zero-width non-joiners
- [ ] Test text normalization

## Phase 07 — Experimental Evaluation

- [ ] Implement Character Error Rate (CER)
- [ ] Implement Word Error Rate (WER)
- [ ] Measure inference latency
- [ ] Evaluate baseline performance
- [ ] Conduct preprocessing experiments
- [ ] Conduct normalization experiments
- [ ] Conduct an ablation study
- [ ] Perform recognition error analysis
- [ ] Generate evaluation tables
- [ ] Generate scientific visualizations
- [ ] Document findings and limitations

## Phase 08 — Application Development

- [ ] Develop an interactive OCR interface
- [ ] Implement image upload
- [ ] Display recognized Persian text
- [ ] Add preprocessing configuration
- [ ] Test the application

## Phase 09 — Software Quality

- [ ] Implement unit tests
- [ ] Implement integration tests
- [ ] Refactor source code
- [ ] Add type hints and docstrings
- [ ] Configure continuous integration
- [ ] Verify reproducibility

## Phase 10 — Documentation

- [ ] Finalize the English README
- [ ] Prepare English technical documentation
- [ ] Prepare the English research report
- [ ] Prepare the Persian academic report
- [ ] Prepare the Persian presentation
- [ ] Organize documentation in Google Drive

## Phase 11 — Academic Portfolio

- [ ] Review the public GitHub repository
- [ ] Add demonstration screenshots
- [ ] Publish verified experimental results
- [ ] Add public research documentation links
- [ ] Create release v1.0.0
- [ ] Prepare a CV project description
- [ ] Prepare an academic interview summary
