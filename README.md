# Fake News and Misinformation Detector (Hindi + English)

Minor project, B.Tech CSE (AI/ML), SRM IST.

> This system estimates whether text resembles known misinformation.
> It does **not** establish whether a claim is true.

**Status:** Stage 0 (setup), Stage 1 (data audit) and Stage 2 (cleaning and splits) Stage 3 (classical baselines) Stage 4 (MuRIL, XLM-R, leave-one-source-out) Stage 5 (robustness checks) Stage 6 (predictor, explanations, similar-claim search) Stage 7 (website) and Stage 8 (report, slides, viva material) complete.

> **Cloning this repository?** The trained model weights (about 5.9 GB), the downloaded datasets and the search index are **not included**: the dataset licences restrict redistribution and the files are too large for GitHub. The code, tests, saved metrics (`reports/`) and written findings (`docs/`) are included. To rebuild what the website needs, run Setup below, then:
> 1. `fnd.data.download` and `fnd.build_dataset` (Stages 1 and 2) to get the data.
> 2. `fnd.train_transformer --model muril --seeds 44` (Stage 4, about 13 minutes on a CUDA GPU) to train the model the website uses.
> 3. `fnd.retrieval build` (Stage 6) to build the similar-claim index.
>
> Without these files the website still opens, but the detector says the model is unavailable.

## Setup (Windows, Python 3.12)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install --no-deps -e .
```

## Check that everything works

```powershell
.\.venv\Scripts\python.exe -m fnd.check_env
.\.venv\Scripts\python.exe -m pytest
```

The first run downloads the two pretrained models from Hugging Face.

## Download and audit the data (Stage 1)

```powershell
.\.venv\Scripts\python.exe -I -m fnd.data.download   # about 500 MB, records SHA-256 fingerprints
.\.venv\Scripts\python.exe -I -m fnd.audit           # writes reports/data_audit.md and .json
```

Results and what they mean: [docs/data_audit_findings.md](docs/data_audit_findings.md).

## Build the cleaned train / validation / test sets (Stage 2)

```powershell
.\.venv\Scripts\python.exe -I -m fnd.build_dataset   # writes data/processed/*.csv (about 1 minute)
.\.venv\Scripts\python.exe -I -m fnd.audit --cleaned # checks the cleaned data for shortcuts
```

Results and remaining weaknesses: [docs/dataset_build_findings.md](docs/dataset_build_findings.md).

## Folders

| Path | Contents |
|---|---|
| `config.yaml` | All settings: seed, paths, model versions |
| `src/fnd/` | Project code |
| `tests/` | Automated tests |
| `reports/` | Saved metrics and figures |
| `docs/` | Written findings for the report |
| `data/raw/`, `models/` | Created by scripts, not committed (licences, size) |
| `data/manifest.json` | Fingerprints of every downloaded file (committed) |

## Classical baselines (Stage 3)

```powershell
.\.venv\Scripts\python.exe -I -m fnd.train_classical
```

Results and what they mean: [docs/classical_findings.md](docs/classical_findings.md).

## Transformers and leave-one-source-out (Stage 4)

```powershell
.\.venv\Scripts\python.exe -I -m fnd.train_transformer --model muril   # then --model xlmr, then --aggregate
.\.venv\Scripts\python.exe -I -m fnd.loso
```

Results and limits: [docs/transformer_findings.md](docs/transformer_findings.md). Needs a CUDA GPU (about 13 to 19 min per run on an RTX 4070 Laptop).

## Robustness checks (Stage 5)

```powershell
.\.venv\Scripts\python.exe -I -m fnd.crosslingual
.\.venv\Scripts\python.exe -I -m fnd.isot_leakage
.\.venv\Scripts\python.exe -I -m fnd.calibration
.\.venv\Scripts\python.exe -I -m fnd.error_analysis
```

Results and what they mean: [docs/stage5_findings.md](docs/stage5_findings.md).

## Predictor, explanations and similar fact-checked claims (Stage 6)

```powershell
.\.venv\Scripts\python.exe -I -m fnd.retrieval build
.\.venv\Scripts\python.exe -I -m fnd.retrieval search "Drinking hot water cures coronavirus"
.\.venv\Scripts\python.exe -I -m fnd.explain
```

Results, the hand-judged precision of the search, and what they mean: [docs/stage6_findings.md](docs/stage6_findings.md).
The predictor (`fnd.predict.Detector`) runs on a CPU as well (about 0.03 s per text).

## The website (Stage 7)

```powershell
.\.venv\Scripts\python.exe -I -m fnd.web
```

Then open <http://127.0.0.1:8000>. It listens on this computer only. Loading the model takes a few seconds. Pages: Home, Detector, Results, How it works, About, with an English / Hindi switch. Without the model files the pages still open and the detector says the model is unavailable.

- Text and link checks, verdict with a "not sure" band, highlighted words (only when one clearly stands out), similar fact-checked claims.
- The link feature downloads a page on the server, so it is protected against server-side request forgery (internal addresses, redirects, DNS tricks, size and time limits). See [docs/stage7_findings.md](docs/stage7_findings.md).
- Text you enter is analysed in memory and never stored or logged.
- The Results page reads its numbers from the files in `reports/`.

## Report, presentation and viva material (Stage 8)

- [docs/report_outline.md](docs/report_outline.md): section-by-section report plan with the evidence file for each section.
- [docs/slides_outline.md](docs/slides_outline.md): 14 slides and a 2-minute demo script.
- [docs/viva_qa.md](docs/viva_qa.md): 30 likely questions with short answers.
- [docs/limitations_and_risks.md](docs/limitations_and_risks.md): limitations, ethics and risks, each with its evidence.

Per-stage findings: `docs/data_audit_findings.md`, `dataset_build_findings.md`, `classical_findings.md`, `transformer_findings.md`, `stage5_findings.md`, `stage6_findings.md`, `stage7_findings.md`.
