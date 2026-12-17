# Fake News and Misinformation Detector (Hindi + English)

Minor project, B.Tech CSE (AI/ML), SRM IST.

> This system estimates whether text resembles known misinformation.
> It does **not** establish whether a claim is true.

**Status:** Stage 0 (setup) complete. No model has been trained yet.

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

## Folders

| Path | Contents |
|---|---|
| `config.yaml` | All settings: seed, paths, model versions |
| `src/fnd/` | Project code |
| `tests/` | Automated tests |
| `reports/` | Saved metrics and figures |
| `data/`, `models/` | Created by scripts, not committed |
