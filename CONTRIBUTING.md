# Contributing to Persian Vision OCR

Contributions should preserve research integrity, reproducibility and the documented scope: printed Persian text-line recognition with a pretrained engine.

## Development workflow

1. Fork or branch from `main`; create a Python 3.12 virtual environment.
2. Install `requirements.txt` and run `python -m pip check`.
3. Make a focused change and add relevant tests using synthetic inputs where possible.
4. Run the following from the repository root:

```bash
python -m compileall -q src scripts tests app.py
python -m pytest tests -q --cov=src --cov-report=term-missing --cov-fail-under=95
python -m pytest tests/test_final_statistics.py -q
```

5. Review `git diff --check` and the staged files. Describe the change, validation, limitations and any effect on experimental compatibility in the pull request. CI must pass. Prefer descriptive commits (`fix:`, `test:`, `docs:`, `refactor:`).

## Research safeguards

- Do not modify the frozen protocol or historical artifacts to improve reported test results. Use pilot/development data for new choices, and document new experiments separately.
- Keep prediction-only and symmetric metrics distinct. Retain empty predictions and report negative or inconclusive outcomes.
- For exact historical source provenance use the v0.7.0 research tag; do not silently replace old results with new measurements.
- Preserve public/private data boundaries. Never commit `configs/local_config.json`, raw IDPL-PFOD data, pretrained models, credentials, private reports or sample-level restricted outputs.
- Do not introduce unverified licensing claims. The MIT license covers original project code, not third-party assets.
- Update relevant README, tests, changelog and reproducibility instructions with substantive changes. Avoid claiming peer review or validated handwriting/full-page recognition.

## Issues and security

For a bug report, include the commit/version, OS, Python/Tesseract versions, reproducible commands, expected/actual behavior and a safe synthetic example. Redact private paths and texts. Report sensitive vulnerabilities privately to the maintainer rather than posting secrets or exploit details publicly.

See [PROJECT_GOVERNANCE.md](PROJECT_GOVERNANCE.md) and [REPRODUCIBILITY.md](REPRODUCIBILITY.md).

## Project documentation

- [Source repository](https://github.com/Amirgz-83/persian-vision-ocr)
- [Google Drive — Persian Vision OCR](https://drive.google.com/drive/folders/1HO2EiPoUv0v2xOoynXANviu9GTj3ZK4J?usp=drive_link) (access subject to sharing permissions).
