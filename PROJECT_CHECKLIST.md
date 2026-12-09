# Persian Vision OCR — Project Roadmap

**Author:** Amirhossein Goudarzi
**Project Type:** Academic Research and Portfolio
**Project Status:** Release preparation — experimental research, application and software quality validation complete; final academic deliverables and v1.0.0 publication pending

## Phase 00 — Research Planning

- [x] Define the research topic
- [x] Define academic and portfolio objectives
- [x] Define the research question
- [x] Finalize the research hypotheses
- [x] Finalize the research proposal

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
- [x] Commit and push governance documentation
- [x] Create annotated Git tag v0.5.0
- [ ] Publish GitHub release v0.5.0

## Phase 06 — Persian NLP & Text Normalization

- [x] Analyze Unicode character frequencies
- [x] Inspect reference and prediction code points
- [x] Identify Arabic-Persian character variations
- [x] Define conservative normalization policies
- [x] Implement Unicode NFC normalization
- [x] Implement Arabic-Persian character mapping
- [x] Implement configurable digit normalization
- [x] Implement configurable diacritic handling
- [x] Implement whitespace normalization
- [x] Implement zero-width non-joiner handling
- [x] Implement configurable text normalization pipeline
- [x] Define normalization presets
- [x] Verify preservation of original OCR predictions
- [x] Verify normalization idempotence
- [x] Implement normalization unit tests
- [x] Evaluate saved pilot OCR predictions
- [x] Compare raw and normalized CER
- [x] Compare raw and normalized WER
- [x] Perform paired recognition error analysis
- [x] Document normalization limitations
- [x] Complete automated validation
- [x] Update README and CHANGELOG
- [ ] Update technical documentation
- [ ] Update experimental research reports
- [ ] Update academic portfolio evidence
- [x] Commit and push Phase 06 changes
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

- [x] Verify frozen experimental partitions
- [x] Verify dataset and model checksums
- [x] Define experimental configuration matrix
- [x] Screen preprocessing presets using pilot data
- [x] Compare PSM 6 and PSM 7
- [x] Evaluate preprocessing accuracy
- [x] Investigate image upscaling as an additional condition
- [x] Evaluate Persian text normalization
- [x] Conduct controlled ablation experiments
- [x] Evaluate candidate configurations on development data
- [x] Analyze computational performance
- [x] Perform paired statistical comparisons
- [x] Estimate uncertainty and confidence intervals
- [x] Analyze background-dependent recognition performance
- [x] Analyze font and font-size performance in the pilot baseline
- [ ] Extend subgroup analysis of final configuration to font and font size (optional follow-up; no test-based tuning)
- [x] Select final experimental configurations
- [x] Freeze final evaluation settings

### Held-Out Test Evaluation

- [x] Verify final test manifest checksum
- [x] Evaluate frozen configurations on held-out test data
- [x] Report raw recognition metrics
- [x] Report normalized recognition metrics
- [x] Compare final results against the baseline
- [x] Perform final recognition error analysis
- [x] Generate final evaluation tables
- [x] Generate scientific visualizations
- [x] Evaluate research hypotheses
- [x] Document research findings
- [x] Document experimental limitations

### Research Publication Readiness

- [x] Document research reproduction commands
- [x] Validate a clean-install reproduction (Phase 09)
- [x] Record complete experimental configurations
- [x] Update README with verified results
- [x] Update CHANGELOG
- [ ] Update technical and research documentation
- [ ] Update academic portfolio evidence
- [x] Complete automated validation
- [x] Commit and push Phase 07 experimental code (`19d885e`)
- [x] Commit and push Phase 07 documentation synchronization (`1748daa`)
- [x] Archive 60 experimental files in private Drive (author-confirmed)
- [ ] Confirm final versions and commit references in private reports and registers
- [x] Publish development milestone v0.7.0 (pre-release)

Research computation is complete. Release publication, private-document
verification and additional quality checks are tracked separately. H4 was
not evaluated; the alternative OCR engine remains optional.

## Phase 08 — Application Development

- [x] Define application requirements
- [x] Design application architecture
- [x] Develop an interactive OCR interface
- [x] Implement image upload
- [x] Implement input image validation
- [x] Display the original image
- [x] Display preprocessed images
- [x] Display raw Persian OCR output
- [x] Display normalized Persian OCR output
- [x] Support right-to-left Persian text
- [x] Add preprocessing configuration
- [x] Add normalization configuration
- [x] Add OCR configuration
- [x] Display processing latency
- [x] Implement text export functionality
- [x] Implement application error handling
- [x] Test the application (425 local tests; manual UI acceptance)
- [x] Benchmark application service on 100 pilot images (1,000 timed executions)
- [x] Verify prediction consistency and source preservation
- [x] Record original demo diagnostics, including unsuccessful runs
- [x] Prepare demonstration screenshots
- [x] Prepare an academic demonstration
- [x] Update README and CHANGELOG
- [x] Update application documentation (author-confirmed private architecture and benchmark reports)
- [x] Update academic portfolio evidence
- [x] Commit and push implementation, benchmark and demo (`ada2b64`)
- [x] Commit and push Phase 08 changes
- [x] Publish development milestone v0.8.0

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
- [x] Refactor duplicated implementation
- [x] Expand integration testing
- [x] Expand regression testing
- [x] Measure automated test coverage
- [x] Review dependency compatibility
- [x] Configure GitHub Actions
- [x] Verify continuous integration workflows
- [x] Add verified CI status badge
- [x] Review dependency security
- [x] Verify executable paths containing spaces
- [x] Verify clean-install reproducibility
- [x] Investigate cross-platform compatibility
- [x] Create CONTRIBUTING.md
- [x] Create CITATION.cff
- [x] Finalize reproducibility documentation
- [x] Update README and CHANGELOG
- [x] Update academic portfolio evidence
- [x] Commit and push Phase 09 changes
- Intermediate v0.9.0 release intentionally omitted; next publication is v1.0.0.

Phase 09 validation: 485 tests, 97.15% development core coverage and 96.88%
clean Windows core coverage; Linux CI passed. Real Linux OCR and macOS remain
unverified. Architecture/type-hint review is limited to targeted audit and does
not claim exhaustive validation. Remaining publication and private-document
checks are retained below; see REPRODUCIBILITY.md.

## Phase 10 — Research & Technical Documentation

- [ ] Review the final research proposal
- [ ] Review research questions and hypotheses
- [x] Consolidate the experimental methodology
- [x] Consolidate verified research results
- [ ] Review all research figures
- [ ] Review all evaluation tables
- [x] Finalize English technical documentation
- [x] Prepare the English research report
- [x] Prepare the Persian academic report
- [x] Prepare the Persian academic presentation
- [ ] Complete literature references
- [x] Document scientific contributions
- [x] Document research limitations
- [x] Document future research directions
- [ ] Verify dataset and model attribution
- [ ] Review public documentation permissions
- [ ] Verify documentation version history
- [ ] Verify associated source-code commits
- [x] Finalize the English README
- [x] Update CHANGELOG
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
- [x] Prepare public demonstration screenshots
- [ ] Prepare a project demonstration video
- [ ] Publish verified experimental results
- [x] Add owner-provided [research documentation folder link](https://drive.google.com/drive/folders/1HO2EiPoUv0v2xOoynXANviu9GTj3ZK4J?usp=drive_link) to repository documentation
- [ ] Verify public access and reciprocal GitHub links in final Drive documents
- [x] Prepare an English project abstract
- [x] Prepare a one-page academic project summary
- [x] Prepare an English CV project description
- [x] Prepare concise CV achievement statements
- [x] Prepare a research contribution summary
- [x] Prepare an academic interview summary
- [x] Prepare technical interview questions and answers
- [x] Document individual research contributions
- [x] Document engineering skills demonstrated
- [x] Document research methodology skills demonstrated
- [x] Prepare final reproducibility instructions
- [ ] Review all academic claims against verified evidence
- [ ] Review third-party redistribution permissions
- [ ] Complete final repository quality review
- [ ] Complete final automated validation
- [x] Finalize CHANGELOG for version 1.0.0
- [ ] Commit and push final project changes
- [ ] Create annotated Git tag v1.0.0
- [ ] Publish GitHub release v1.0.0
- [ ] Verify final public repository and release

Final release gate: CI runs #1–#3 passed through `0129167`. Final commit CI,
publication, backup, public permissions and confirmation of remaining Drive
updates must be checked separately. Optional exhaustive reviews and video are
not claimed as completed.
