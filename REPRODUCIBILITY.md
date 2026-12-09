# Reproducibility and software validation

**Project:** Persian Vision OCR  
**Author:** Amirhossein Goudarzi  
**Scope:** v1.0.0 release preparation, December 2026  
**Source snapshot reviewed:** `c8435823b2e66bff77e7d6ef77343050970b1804`

**Source repository:** [GitHub](https://github.com/Amirgz-83/persian-vision-ocr)  
**Academic documentation:** [Google Drive — Persian Vision OCR](https://drive.google.com/drive/folders/1HO2EiPoUv0v2xOoynXANviu9GTj3ZK4J?usp=drive_link)  

Access to Drive materials is subject to sharing permissions; private data and
restricted artifacts are not required for the automated tests.

## 1. Reproduction levels

| Level | Evidence | Status |
| --- | --- | --- |
| Python installation and automated tests | Fresh clone and venv, same Windows computer | Verified |
| Independent operating-system CI | Ubuntu 24.04, Python 3.12.2, workflow at `21ba38d` | Verified |
| Native OCR and application | Existing matching Windows Tesseract/model, pilot image and original demo | Verified |
| Full 3,000-image experiment in clean environment | Not rerun during quality assurance | Not independently verified |
| New hardware / native Linux OCR / macOS | Not tested | Unverified |

The scientific results belong to research milestone v0.7.0; application benchmark and original diagnostic evidence belong to v0.8.0. Software verification does not replace independent scientific replication.

## 2. Python setup

From a fresh location:

```bash
git clone https://github.com/Amirgz-83/persian-vision-ocr.git
cd persian-vision-ocr
python -m venv .venv
```

Activate with `.venv\Scripts\activate.bat` in Windows CMD, or `source .venv/bin/activate` on POSIX shells. Use Python 3.12.2 for closest compatibility. The latter setup is verified for automated Linux CI, not real OCR on Linux or macOS.

```bash
python -m pip install -r requirements.txt
python -m pip check
python check_environment.py
python -m compileall -q src scripts tests app.py
python -m pytest tests -q --cov=src --cov-report=term-missing --cov-fail-under=95
```

For the expanded coverage scope:

```bash
python -m pytest tests -q --cov=src --cov=scripts.analyze_final_statistics --cov-report=term-missing --cov-report=xml
```

The automated suite uses synthetic/mocked inputs and does not require the research dataset or matching native engine. See `.github/workflows/ci.yml` for Linux system dependencies. The demo generator `scripts/create_demo_image.py` uses Windows Tahoma; the existing bundled PNG is sufficient for the demo, and regenerating it can change the asset. Do not regenerate it for comparison.

## 3. Native OCR configuration

Install Tesseract separately with the `fas` language data. Copy `configs/config.example.json` to `configs/local_config.json` **in the clone being tested**. Set the actual executable and tessdata directory, and set dataset/model/result paths if needed. Use absolute paths or project-relative paths, forward slashes in JSON or escaped backslashes. Set a separate results root for new experiments. Keep the private file untracked. A PATH-installed executable can be discovered automatically, but an explicit tessdata path may be necessary (especially on Linux).

Original Windows engine: Tesseract 5.5.3.20260724, Leptonica 1.87.0. The model family/upstream revision is not independently established; match the SHA-256 below for historical reproduction. Different versions/models can produce different predictions.

For a dataset-free smoke test:

```bash
python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8502
```

Open the local URL, upload `assets/demo/persian_demo.png`, paste `assets/demo/persian_demo_reference.txt`, select Advanced / P00_raw / N11_conservative_digits / OEM 1 / PSM 7. The verified matching Windows engine returned exact text (53 reference characters, 10 words, zero CER/WER). Download Raw TXT, Normalized TXT and Result JSON. Research mode (2×) returned an empty prediction on this same image; this known failure must not be hidden. The dashboard displays historical metrics, not live evaluation.

With the original dataset configured, run:

```bash
python -m scripts.verify_ocr_portability
python -m scripts.verify_application
```

These scripts use pilot image 21969. The baseline reproduced CER 13.3333% and WER 53.3333%; the research configuration reproduced CER 4.00% and WER 20.00%. The original and copied engine paths containing spaces produced identical nonempty output; the model hash matched. This is a sample-level check, not evidence of universal output equivalence.

## 4. Historical research integrity

Dataset: IDPL-PFOD, original repository https://github.com/FtmsdtHosseini/IDPL-PFOD and paper https://aclanthology.org/2021.nsurl-1.4/. Obtain separately; no explicit redistribution license was identified. The public repository does not include dataset or model files.

| Artifact | SHA-256 |
| --- | --- |
| Frozen protocol (`configs/final_experiment.json`) | `6cda9630729276f783c346038b6881c04c35cb04bdfe6163cc198a6be79854a6` |
| Test manifest | `782c702901cd8198cc4b60edf3e847a30dd9bd600cd7e68d15c0dd9157ed4201` |
| Persian model | `db1c0a91208aff00d3cf1ed2c1d23f76419afd5f024688b4f71adc3f2ce4a505` |
| Original annotation CSV | `e14a105b08279296f38ae798aa60c084bfa1159ce912ed01cd132d1e8340b198` |

Protocol frozen at `dcb6655` before held-out evaluation. For exact historical source, use `v0.7.0` in a separate clone; the subsequent behavior-preserving refactor changes code hashes. Follow the full script order in that version's README, use matching original artifacts, preserve historical results, and run `python -m scripts.evaluate_final_test --validate-only` before full evaluation. Validation-only is not a full dataset test. Do not tune on held-out data. Recovery after interruption was not independently tested.

Historical held-out corpus CER: 27.063356% baseline versus 20.192223% combined (25.39% relative reduction); WER: 52.701051% versus 35.203662% (33.20% relative reduction). The improved average coexists with increased latency and empty predictions (315 to 368). These figures are not new measurements from the clean install. The study evaluates one dataset and one pretrained engine; no new model was trained.

## 5. Quality assurance evidence

| Scope | Result |
| --- | --- |
| v0.8.0 baseline | 425 tests; initial core coverage measured in Phase 09: 84.94% (643/757) |
| Targeted new tests before duplicate removal | 466 tests; 95.11% (720/757) |
| Core refactor | 91 redundant lines removed; active algorithms preserved |
| Development validation | 485 passing tests; 97.15% (716/737) core statement coverage |
| Statistical script | 61.25% (166/271) statement coverage |
| Combined core/statistics | 87.50% (882/1,008) statement coverage; 485 tests in 5.13 s |
| Fresh Windows environment | 485 passed in 6.59 s; 96.88% (714/737) core coverage; `pip check` passed |
| Linux CI | Run #1 success, 78 s, commit `21ba38d`; 95% core coverage gate passed |
| Python dependency audit | pip-audit 2.10.1, no known vulnerabilities reported in requirements or installed environment at audit time |

Quality commits: `812839e` (core tests/refactoring), `21ba38d` (statistical tests/CI). These are author-supplied execution results, not claims that every script or branch is covered. The exact Linux coverage percentage is not recorded. The audit is time-dependent and excludes native engine and OS security. Re-run it when needed without silently changing research dependency versions.

## 6. Observed installation issues and recovery

- Initial no-cache installation was interrupted during NumPy download with `SSL: DECRYPTION_FAILED_OR_BAD_RECORD_MAC`. `pip check` alone passed even though pytest had not been installed. Installation succeeded on retry after upgrading pip in the isolated environment, using a separate download cache and longer timeout/retries. No research package versions changed. Do not disable TLS verification.
- The initial native OCR run could not find Tesseract because the clone's local configuration still had default empty paths. Editing the correct clone's file resolved the issue without code changes. Verify nonempty paths and file/directory existence before testing.
- Clean core coverage differed by two uncovered statements in `src/ocr.py` from the development environment. The precise cause was not isolated; both runs exceeded the 95% requirement.
- The successful clean environment reused existing dataset and native engine on the same physical machine; download caching was used on retry. Full independent hardware replication, native Linux OCR and macOS are not claimed.

## 7. Release and private evidence

Phase 09 evidence is suitable for an academic engineering portfolio when described with the limitations above. Keep raw experimental archives and private configuration outside Git. Preserve the original reports, protocol and model checksum. The v1.0.0 publication, final academic reports, portfolio synchronization and final release checks are tracked in `PROJECT_CHECKLIST.md`. No intermediate v0.9.0 publication is required.
