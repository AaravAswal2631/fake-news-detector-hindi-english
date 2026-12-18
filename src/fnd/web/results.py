"""The numbers for the Results page, read from the report files written by Stages 3 to 6 (never typed in by hand).

Each section is built on its own: if a report file is missing, only that section is left out.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from fnd.config import project_path
from fnd.retrieval_eval import precision_table

TRANSFORMERS = ("muril", "xlmr")
MODEL_ROWS = ("majority", "style_only", "word_lr", "char_svm")


def _read(path: Path) -> Any | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _r(value: float | None, digits: int = 3) -> float | None:
    return None if value is None else round(float(value), digits)


def _transformer_runs(reports: Path) -> dict[str, list[dict[str, Any]]]:
    runs: dict[str, list[dict[str, Any]]] = {}
    for path in sorted((reports / "transformers").glob("*_seed*.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        model = run.get("model")
        if model and path.stem.startswith(model + "_seed"):          # main runs only: skip debug runs and files we do not recognise
            runs.setdefault(model, []).append(run)
    return runs


def _mean(runs: list[dict[str, Any]], getter) -> float:
    return float(np.mean([getter(r) for r in runs]))


def models_section(reports: Path) -> list[dict[str, Any]] | None:
    """One row per model: F1 on our own test split vs. on data from other sources."""
    classical = _read(reports / "classical_metrics.json")
    runs = _transformer_runs(reports)
    if classical is None and not runs:
        return None
    rows = []
    for name in MODEL_ROWS:
        if classical and name in classical:
            c = classical[name]
            rows.append({"model": name, "seeds": 1, "test_f1": _r(c["test"]["macro_f1"]), "hindi_f1": _r(c["test_by_language"]["hi"]["macro_f1"]),
                         "english_f1": _r(c["test_by_language"]["en"]["macro_f1"]), "liar2_f1": _r(c["outside"]["liar2"]["macro_f1"]), "liar2_auc": _r(c["outside"]["liar2"]["roc_auc"]),
                         "isot_f1": _r(c["outside"]["isot"]["macro_f1"]), "xfact_recall": _r(c["outside"]["xfact_hi"].get("recall_fake"))})
    for name in TRANSFORMERS:
        if name in runs:
            rs = runs[name]
            rows.append({"model": name, "seeds": len(rs), "test_f1": _r(_mean(rs, lambda r: r["test"]["macro_f1"])),
                         "hindi_f1": _r(_mean(rs, lambda r: r["test_by_language"]["hi"]["macro_f1"])), "english_f1": _r(_mean(rs, lambda r: r["test_by_language"]["en"]["macro_f1"])),
                         "liar2_f1": _r(_mean(rs, lambda r: r["outside"]["liar2"]["macro_f1"])), "liar2_auc": _r(_mean(rs, lambda r: r["outside"]["liar2"]["roc_auc"])),
                         "isot_f1": _r(_mean(rs, lambda r: r["outside"]["isot"]["macro_f1"])), "xfact_recall": _r(_mean(rs, lambda r: r["outside"]["xfact_hi"]["recall_fake"]))})
    return rows


def source_oracle(reports: Path) -> float | None:
    """Macro-F1 of guessing the label from the data source alone (never reading the text)."""
    classical = _read(reports / "classical_metrics.json")
    return _r(classical["source_majority_oracle"]["test"]["macro_f1"]) if classical else None


def loso_section(reports: Path) -> list[dict[str, Any]] | None:
    """Accuracy on each source when it was in training (seen) and when it was held out (unseen)."""
    folder = reports / "loso"
    main = _read(reports / "transformers" / "muril_seed42.json")
    files = sorted(folder.glob("muril_*_seed42.json")) if folder.exists() else []
    if not files or main is None:
        return None
    rows = []
    for path in files:
        run = json.loads(path.read_text(encoding="utf-8"))
        source = run["held_out"]
        classical = _read(folder / f"char_svm_{source}.json")
        m = run["held_out_metrics"]
        rows.append({"source": source, "rows": m["n"], "fake_share": _r(m["fake_share"], 2), "seen_accuracy": _r(main["test_by_source"].get(source, {}).get("accuracy")),
                     "unseen_accuracy": _r(m["accuracy"]), "unseen_auc": _r(m.get("roc_auc")),
                     "classical_unseen_accuracy": _r(classical["held_out_metrics"]["accuracy"]) if classical else None})
    return rows


def calibration_section(reports: Path) -> list[dict[str, Any]] | None:
    """Confidence vs. real accuracy of the six-model ensemble."""
    data = _read(reports / "calibration.json")
    if data is None:
        return None
    sets = data["systems"]["ensemble (mean of 6)"]["sets"]
    return [{"data": name, "accuracy": s["raw"]["accuracy"], "mean_confidence": s["raw"]["mean_confidence"], "ece": s["raw"]["ece"], "confident_and_wrong": s["raw"]["wrong_and_90pc_sure"]}
            for name, s in sets.items()]


def crosslingual_section(reports: Path) -> list[dict[str, Any]] | None:
    """Trained on one language, tested on both."""
    folder = reports / "crosslingual"
    files = sorted(folder.glob("*_seed*.json")) if folder.exists() else []
    if not files:
        return None
    rows = []
    for path in files:
        run = json.loads(path.read_text(encoding="utf-8"))
        rows.append({"model": run["model"], "trained_on": run["trained_on"], "hindi_f1": _r(run["tests"]["hi"]["macro_f1"]), "english_f1": _r(run["tests"]["en"]["macro_f1"])})
    return rows


def isot_section(reports: Path) -> dict[str, Any] | None:
    """The ISOT leakage experiment in four numbers."""
    data = _read(reports / "isot_leakage.json")
    if data is None:
        return None
    v = data["variants"]["first 60 words"]
    return {"rule_accuracy": _r(data["rule_reuters"]["accuracy"]), "reuters_share_real": data["reuters_share"]["real"], "reuters_share_fake": data["reuters_share"]["fake"],
            "inside_f1": _r(v["inside_isot"]["macro_f1"]), "our_test_f1": _r(v["our_test_split"]["macro_f1"]), "liar2_f1": _r(v["liar2"]["macro_f1"])}


def retrieval_section(reports: Path) -> dict[str, Any] | None:
    """How many hand-judged search matches were the same claim, at the two similarity levels the page uses."""
    judgements = _read(reports / "retrieval_judgements.json")
    if judgements is None:
        return None
    table = precision_table(judgements)
    out: dict[str, Any] = {}
    for low in (0.6, 0.7):
        pairs = [(a, n) for band, (a, _, n) in table.items() if float(band.split()[1].split("-")[0]) >= low - 1e-9]
        out[f"at_{low}"] = {"same_claim": sum(a for a, _ in pairs), "judged": sum(n for _, n in pairs)}
    return out


def explanation_section(reports: Path) -> dict[str, Any] | None:
    """How faithful the word explanations are on texts that have a clear single-word driver."""
    data = _read(reports / "explanation_eval.json")
    if data is None:
        return None
    row = next(r for r in data["rows"] if r["method"] == "occlusion")
    return {"share_clear_driver": row["share_clear_driver"], "flip_explained": row["flip_rate_explained_clear"], "flip_random": row["flip_rate_random_clear"]}


def build_results(reports: Path | None = None) -> dict[str, Any]:
    """All sections that can be built from the files that exist."""
    reports = reports or project_path("reports")
    sections = {"models": models_section(reports), "source_oracle_f1": source_oracle(reports), "loso": loso_section(reports), "calibration": calibration_section(reports),
                "crosslingual": crosslingual_section(reports), "isot": isot_section(reports), "retrieval": retrieval_section(reports), "explanation": explanation_section(reports)}
    return {k: v for k, v in sections.items() if v is not None}
