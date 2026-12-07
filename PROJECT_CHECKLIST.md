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
- [x] Commit and push Phase 05 changes

### Optional OCR Model Extension

- [ ] Select an alternative OCR model
- [ ] Implement alternative OCR inference
- [ ] Compare OCR model performance

## Milestone 05A — Repository Governance & Academic Portfolio

- [x] Audit the complete README
- [x] Audit the project roadmap
- [x] Consolidate research and technical descriptions
- [x] Establish project versioning strategy
- [x] Create CHANGELOG.md
- [x] Create PROJECT_GOVERNANCE.md
- [x] Complete final Markdown validation
- [x] Synchronize remaining roadmap phases
- [x] Establish documentation versioning standards
- [x] Create research progress log
- [x] Create documentation register
- [x] Create academic portfolio evidence log
- [x] Finalize the research hypotheses
- [x] Record verified academic milestones
- [ ] Complete repository publication review
- [ ] Commit and push governance documentation
- [ ] Create annotated Git tag v0.5.0
- [ ] Publish GitHub release v0.5.0

## Phase 06 — Persian NLP & Text Normalization

- [ ] Analyze Unicode character frequencies
- [ ] Inspect reference and prediction code points
- [ ] Identify Arabic-Persian character variations
- [ ] Define conservative normalization policies
- [ ] Implement Unicode NFC normalization
- [ ] Implement Arabic-Persian character mapping
- [ ] Implement configurable digit normalization
- [ ] Implement configurable diacritic handling
- [ ] Implement whitespace normalization
- [ ] Implement zero-width non-joiner handling
- [ ] Implement configurable text normalization pipeline
- [ ] Define normalization presets
- [ ] Verify preservation of original OCR predictions
- [ ] Verify normalization idempotence
- [ ] Implement normalization unit tests
- [ ] Evaluate saved pilot OCR predictions
- [ ] Compare raw and normalized CER
- [ ] Compare raw and normalized WER
- [ ] Perform paired recognition error analysis
- [ ] Document normalization limitations
- [ ] Complete automated validation
- [ ] Update README and CHANGELOG
- [ ] Update technical documentation
- [ ] Update experimental research reports
- [ ] Update academic portfolio evidence
- [ ] Commit and push Phase 06 changes
- [ ] Publish development milestone v0.6.0

## Phase 07 — Experimental Evaluation & Research

### Existing Evaluation Infrastructure

- [x] Implement Character Error Rate (CER)
- [x] Implement Word Error Rate (WER)
- [x] Implement OCR latency measurement
- [x] Implement character error decomposition
- [x] Implement word error decomposition
- [x] Complete pilot OCR baseline evaluation
- [x] Complete preliminary recognition error analysis

### Controlled Comparative Experiments

- [ ] Verify frozen experimental partitions
- [ ] Verify dataset and model checksums
- [ ] Define experimental configuration matrix
- [ ] Screen preprocessing presets using pilot data
- [ ] Compare PSM 6 and PSM 7
- [ ] Evaluate preprocessing accuracy
- [ ] Investigate image upscaling as an additional condition
- [ ] Evaluate Persian text normalization
- [ ] Conduct controlled ablation experiments
- [ ] Evaluate candidate configurations on development data
- [ ] Analyze computational performance
- [ ] Perform paired statistical comparisons
- [ ] Estimate uncertainty and confidence intervals
- [ ] Analyze background-dependent recognition performance
- [ ] Analyze font and font-size performance
- [ ] Select final experimental configurations
- [ ] Freeze final evaluation settings

### Held-Out Test Evaluation

- [ ] Verify final test manifest checksum
- [ ] Evaluate frozen configurations on held-out test data
- [ ] Report raw recognition metrics
- [ ] Report normalized recognition metrics
- [ ] Compare final results against the baseline
- [ ] Perform final recognition error analysis
- [ ] Generate final evaluation tables
- [ ] Generate scientific visualizations
- [ ] Evaluate research hypotheses
- [ ] Document research findings
- [ ] Document experimental limitations

### Research Publication Readiness

- [ ] Prepare reproducibility guide
- [ ] Record complete experimental configurations
- [ ] Update README with verified results
- [ ] Update CHANGELOG
- [ ] Update technical and research documentation
- [ ] Update academic portfolio evidence
- [ ] Complete automated validation
- [ ] Commit and push Phase 07 changes
- [ ] Publish development milestone v0.7.0

## Phase 08 — Application Development

- [ ] Define application requirements
- [ ] Design application architecture
- [ ] Develop an interactive OCR interface
- [ ] Implement image upload
- [ ] Implement input image validation
- [ ] Display the original image
- [ ] Display preprocessed images
- [ ] Display raw Persian OCR output
- [ ] Display normalized Persian OCR output
- [ ] Support right-to-left Persian text
- [ ] Add preprocessing configuration
- [ ] Add normalization configuration
- [ ] Add OCR configuration
- [ ] Display processing latency
- [ ] Implement text export functionality
- [ ] Implement application error handling
- [ ] Test the application
- [ ] Prepare demonstration screenshots
- [ ] Prepare an academic demonstration
- [ ] Update README and CHANGELOG
- [ ] Update application documentation
- [ ] Update academic portfolio evidence
- [ ] Commit and push Phase 08 changes
- [ ] Publish development milestone v0.8.0

## Phase 09 — Software Quality & Reproducibility

### Existing Software Quality Infrastructure

- [x] Establish automated unit testing
- [x] Implement dataset validation tests
- [x] Implement preprocessing tests
- [x] Implement preprocessing pipeline tests
- [x] Implement OCR metric tests
- [x] Implement OCR interface tests
- [x] Implement OCR regression tests
- [x] Verify model directory portability
- [x] Establish project governance standards

### Additional Quality Assurance

- [ ] Review complete source-code architecture
- [ ] Review type hints and docstrings
- [ ] Refactor duplicated implementation
- [ ] Expand integration testing
- [ ] Expand regression testing
- [ ] Measure automated test coverage
- [ ] Review dependency compatibility
- [ ] Configure GitHub Actions
- [ ] Verify continuous integration workflows
- [ ] Add verified CI status badge
- [ ] Review dependency security
- [ ] Verify executable paths containing spaces
- [ ] Verify clean-install reproducibility
- [ ] Investigate cross-platform compatibility
- [ ] Create CONTRIBUTING.md
- [ ] Create CITATION.cff
- [ ] Finalize reproducibility documentation
- [ ] Update README and CHANGELOG
- [ ] Update academic portfolio evidence
- [ ] Commit and push Phase 09 changes
- [ ] Publish development milestone v0.9.0

## Phase 10 — Research & Technical Documentation

- [ ] Review the final research proposal
- [ ] Review research questions and hypotheses
- [ ] Consolidate the experimental methodology
- [ ] Consolidate verified research results
- [ ] Review all research figures
- [ ] Review all evaluation tables
- [ ] Finalize English technical documentation
- [ ] Prepare the English research report
- [ ] Prepare the Persian academic report
- [ ] Prepare the Persian academic presentation
- [ ] Complete literature references
- [ ] Document scientific contributions
- [ ] Document research limitations
- [ ] Document future research directions
- [ ] Verify dataset and model attribution
- [ ] Review public documentation permissions
- [ ] Verify documentation version history
- [ ] Verify associated source-code commits
- [ ] Finalize the English README
- [ ] Update CHANGELOG
- [ ] Finalize documentation register
- [ ] Organize final Google Drive deliverables
- [ ] Commit and push documentation changes

## Phase 11 — Academic Portfolio & Application Readiness

- [ ] Review the complete public GitHub repository
- [ ] Verify academic author attribution
- [ ] Verify project description and repository topics
- [ ] Finalize verified research milestone records
- [ ] Finalize academic portfolio evidence log
- [ ] Select representative scientific figures
- [ ] Prepare public demonstration screenshots
- [ ] Prepare a project demonstration video
- [ ] Publish verified experimental results
- [ ] Add approved public research documentation links
- [ ] Prepare an English project abstract
- [ ] Prepare a one-page academic project summary
- [ ] Prepare an English CV project description
- [ ] Prepare concise CV achievement statements
- [ ] Prepare a research contribution summary
- [ ] Prepare an academic interview summary
- [ ] Prepare technical interview questions and answers
- [ ] Document individual research contributions
- [ ] Document engineering skills demonstrated
- [ ] Document research methodology skills demonstrated
- [ ] Prepare final reproducibility instructions
- [ ] Review all academic claims against verified evidence
- [ ] Review third-party redistribution permissions
- [ ] Complete final repository quality review
- [ ] Complete final automated validation
- [ ] Finalize CHANGELOG for version 1.0.0
- [ ] Commit and push final project changes
- [ ] Create annotated Git tag v1.0.0
- [ ] Publish GitHub release v1.0.0
- [ ] Verify final public repository and release
