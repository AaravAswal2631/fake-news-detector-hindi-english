"""Can we trust the model's confidence? And when should the app say "Uncertain"?

Definitions (plain words):
  confidence      how sure the model is about the answer it gives: max(P(fake), P(real)), between 0.5 and 1.
  calibrated      "of the texts where the model says 90% sure, about 90% are really right".
  ECE             expected calibration error: the average gap between confidence and real accuracy (0 = perfect).
  temperature T   one number that softens (T>1) or sharpens (T<1) a model's probabilities; fitted on validation.
  Uncertain band  if confidence < tau the app does not give a verdict. tau is chosen on validation data.
  error-detection AUC  how well confidence separates right answers from wrong ones (0.5 = useless, 1 = perfect).

What we compare: one model (MuRIL seed 42), and the average of all six fine-tuned models (an ensemble),
on our test split (same sources as training) and on data from other sources (LIAR2, ISOT, X-Fact Hindi).

Run with:  python -I -m fnd.calibration      (scores the validation split once with each saved model, about 2 minutes)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.metrics import roc_auc_score

from fnd.build_dataset import load_processed
from fnd.config import load_config, project_path
from fnd.evaluate import compute_metrics

RUNS = [f"{m}_seed{s}" for m in ("muril", "xlmr") for s in (42, 43, 44)]
SETS = ("test", "liar2", "isot", "xfact_hi")
TARGET_ACCURACY = 0.95            # on validation: among the texts we do answer, aim for this accuracy
EPS = 1e-6


def logit(p: np.ndarray) -> np.ndarray:
    """log(p / (1 - p)), safe at 0 and 1."""
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def apply_temperature(p: np.ndarray, temperature: float) -> np.ndarray:
    """Soften (T > 1) or sharpen (T < 1) probabilities of the fake class."""
    return 1.0 / (1.0 + np.exp(-logit(p) / temperature))


def fit_temperature(p: np.ndarray, y: np.ndarray) -> float:
    """The T that minimises the log-loss on (validation) data."""
    def loss(log_t: float) -> float:
        q = np.clip(apply_temperature(p, float(np.exp(log_t))), EPS, 1 - EPS)
        return float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q)))
    return float(np.exp(minimize_scalar(loss, bounds=(-3, 3), method="bounded").x))


def confidence(p: np.ndarray) -> np.ndarray:
    """How sure the model is of the answer it gives (0.5 to 1)."""
    return np.maximum(p, 1 - p)


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error with equal-width confidence bins between 0.5 and 1."""
    conf, correct = confidence(p), ((p >= 0.5).astype(int) == y).astype(float)
    edges = np.linspace(0.5, 1.0, bins + 1)
    which = np.clip(np.digitize(conf, edges[1:-1]), 0, bins - 1)
    total = 0.0
    for b in range(bins):
        mask = which == b
        if mask.any():
            total += mask.mean() * abs(correct[mask].mean() - conf[mask].mean())
    return float(total)


def reliability_points(y: np.ndarray, p: np.ndarray, bins: int = 10) -> list[tuple[float, float, int]]:
    """(mean confidence, accuracy, count) for each non-empty confidence bin."""
    conf, correct = confidence(p), ((p >= 0.5).astype(int) == y).astype(float)
    edges = np.linspace(0.5, 1.0, bins + 1)
    which = np.clip(np.digitize(conf, edges[1:-1]), 0, bins - 1)
    return [(float(conf[which == b].mean()), float(correct[which == b].mean()), int((which == b).sum())) for b in range(bins) if (which == b).any()]


def choose_tau(y: np.ndarray, p: np.ndarray, target: float = TARGET_ACCURACY) -> float:
    """Smallest confidence threshold at which the answered validation texts reach `target` accuracy.

    Returns 1.0 (never answer) if no threshold achieves it.
    """
    conf, correct = confidence(p), ((p >= 0.5).astype(int) == y)
    for tau in np.round(np.arange(0.50, 1.0, 0.005), 3):
        answered = conf >= tau
        if answered.sum() >= 50 and correct[answered].mean() >= target:
            return float(tau)
    return 1.0


def error_detection_auc(y: np.ndarray, p: np.ndarray, score: np.ndarray | None = None) -> float | None:
    """How well `score` (default: confidence) ranks correct answers above wrong ones. None if all right or all wrong."""
    correct = ((p >= 0.5).astype(int) == y).astype(int)
    if correct.min() == correct.max():
        return None
    return float(roc_auc_score(correct, confidence(p) if score is None else score))


def summarise(y: np.ndarray, p: np.ndarray, tau: float, agreement: np.ndarray | None = None) -> dict[str, Any]:
    """All calibration numbers for one dataset."""
    conf, pred = confidence(p), (p >= 0.5).astype(int)
    correct, answered = pred == y, confidence(p) >= tau
    out: dict[str, Any] = {
        "n": int(len(y)), "accuracy": round(float(correct.mean()), 4), "mean_confidence": round(float(conf.mean()), 4),
        "ece": round(ece(y, p), 4), "wrong_and_90pc_sure": round(float(((~correct) & (conf >= 0.9)).mean()), 4),
        "error_detection_auc": error_detection_auc(y, p), "answered_share": round(float(answered.mean()), 4),
        "accuracy_when_answered": round(float(correct[answered].mean()), 4) if answered.any() else None,
    }
    if agreement is not None:
        out["error_detection_auc_agreement"] = error_detection_auc(y, p, agreement)
    if answered.sum() and len(set(y[answered].tolist())) == 2:
        out["macro_f1_when_answered"] = compute_metrics(y[answered], pred[answered], p[answered])["macro_f1"]
    return out


SWEEP_TAUS = (0.5, 0.7, 0.9, 0.95, 0.99, 0.995, 0.999)


def sweep(y: np.ndarray, p: np.ndarray, taus: tuple[float, ...] = SWEEP_TAUS) -> list[dict[str, float | None]]:
    """For each confidence threshold: the share of texts answered and the accuracy on those."""
    conf, correct = confidence(p), ((p >= 0.5).astype(int) == y)
    rows = []
    for tau in taus:
        answered = conf >= tau
        rows.append({"tau": tau, "answered_share": round(float(answered.mean()), 4),
                     "accuracy_when_answered": round(float(correct[answered].mean()), 4) if answered.any() else None})
    return rows


def ensure_validation_scores(run_dir: Path) -> None:
    """Score the validation split with the saved weights of one run (once) and store it next to the other predictions."""
    target = run_dir / "val_predictions.csv"
    if target.exists():
        return
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from fnd.train_transformer import free_gpu, pick_device, predict_fake_probability

    val, device = load_processed("val"), pick_device()
    tokenizer = AutoTokenizer.from_pretrained(run_dir / "weights")
    model = AutoModelForSequenceClassification.from_pretrained(run_dir / "weights").to(device)
    cfg = load_config()["training"]
    ids = tokenizer(list(val["text"]), truncation=True, max_length=cfg["max_length"])["input_ids"]
    score = predict_fake_probability(model, ids, tokenizer.pad_token_id, device, cfg["eval_batch_size"])
    pd.DataFrame({"id": val["id"], "label": val["label"], "score": score}).to_csv(target, index=False)
    free_gpu(model)


def load_scores(runs: list[str], name: str, base: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(labels, P(fake) of each run as a matrix runs x texts, ids); checks that all runs saw the same texts."""
    frames = [pd.read_csv(base / run / f"{name}_predictions.csv") for run in runs]
    for f in frames[1:]:
        if not f["id"].equals(frames[0]["id"]):
            raise ValueError(f"runs disagree about the rows of {name}")
    return frames[0]["label"].to_numpy(dtype=int), np.stack([f["score"].to_numpy() for f in frames]), frames[0]["id"].to_numpy()


def analyse(base: Path, runs: list[str] = RUNS) -> dict[str, Any]:
    """The whole calibration study. `base` holds one folder per run."""
    for run in runs:
        ensure_validation_scores(base / run)
    names = ["val", *SETS]
    data = {n: load_scores(runs, n, base) for n in names}
    single = "muril_seed42"
    result: dict[str, Any] = {"runs": runs, "target_accuracy": TARGET_ACCURACY, "systems": {}}
    y_val = data["val"][0]
    systems = {
        f"single ({single})": lambda m, r=runs.index(single): m[r],
        "ensemble (mean of 6)": lambda m: m.mean(axis=0),
    }
    for system, combine in systems.items():
        p_val = combine(data["val"][1])
        temperature = fit_temperature(p_val, y_val)
        tau_raw, tau_cal = choose_tau(y_val, p_val), choose_tau(y_val, apply_temperature(p_val, temperature))
        entry: dict[str, Any] = {"temperature": round(temperature, 3), "tau_raw": tau_raw, "tau_after_temperature": tau_cal, "sets": {}}
        for name in SETS:
            y, matrix, _ = data[name]
            p = combine(matrix)
            agreement = 1.0 - (matrix.max(axis=0) - matrix.min(axis=0)) if system.startswith("ensemble") else None
            entry["sets"][name] = {
                "raw": summarise(y, p, tau_raw, agreement),
                "after_temperature": summarise(y, apply_temperature(p, temperature), tau_cal),
                "reliability": reliability_points(y, p),
                "sweep": sweep(y, p),
            }
        result["systems"][system] = entry
    return result


def to_markdown(r: dict[str, Any]) -> str:
    """Report tables."""
    f = lambda v: "-" if v is None else f"{v:.3f}"  # noqa: E731
    lines = ["# Calibration and the Uncertain band", "",
             f"tau is the smallest confidence at which the answered *validation* texts reach {r['target_accuracy']:.0%} accuracy. Below tau the app says \"Uncertain\". "
             "T = temperature fitted on validation. ECE: 0 is perfectly calibrated.", ""]
    for system, e in r["systems"].items():
        lines += [f"## {system}", "", f"Temperature T = {e['temperature']}; tau = {e['tau_raw']} (raw), {e['tau_after_temperature']} (after temperature).", "",
                  "| data | n | accuracy | mean confidence | ECE raw | ECE after T | confident (>=0.9) and wrong | error-detection AUC | answered at tau | accuracy when answered | macro-F1 when answered |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for name, s in e["sets"].items():
            raw, cal = s["raw"], s["after_temperature"]
            lines.append(f"| {name} | {raw['n']} | {raw['accuracy']:.3f} | {raw['mean_confidence']:.3f} | {raw['ece']:.3f} | {cal['ece']:.3f} | {raw['wrong_and_90pc_sure']:.3f} | "
                         f"{f(raw['error_detection_auc'])} | {raw['answered_share']:.3f} | {f(raw['accuracy_when_answered'])} | {f(raw.get('macro_f1_when_answered'))} |")
        if "error_detection_auc_agreement" in next(iter(e["sets"].values()))["raw"]:
            lines += ["", "Error detection using how much the six models agree instead of confidence (AUC): " +
                      ", ".join(f"{n} {f(s['raw'].get('error_detection_auc_agreement'))}" for n, s in e["sets"].items())]
        lines.append("")
        lines += ["Threshold sweep: share of texts answered / accuracy on those (a stricter tau gives up coverage; does accuracy rise?)", "",
                  "| tau | " + " | ".join(e["sets"]) + " |", "|---|" + "---|" * len(e["sets"])]
        for i, tau in enumerate(SWEEP_TAUS):
            cells = [f"{s['sweep'][i]['answered_share']:.2f} / {f(s['sweep'][i]['accuracy_when_answered'])}" for s in e["sets"].values()]
            lines.append(f"| {tau} | " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


def plot(r: dict[str, Any], path: Path) -> None:
    """Reliability diagram of the ensemble: points on the diagonal = trustworthy confidence."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colours = {"test": "#1f77b4", "liar2": "#d62728", "isot": "#2ca02c", "xfact_hi": "#9467bd"}
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    ax.plot([0.5, 1], [0.5, 1], "--", color="grey", label="perfectly calibrated")
    for name, s in r["systems"]["ensemble (mean of 6)"]["sets"].items():
        pts = s["reliability"]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "o-", color=colours[name], label=name)
    ax.set(xlabel="confidence (how sure the model says it is)", ylabel="accuracy (how often it is right)", title="Ensemble reliability: our split vs other sources", xlim=(0.5, 1.0), ylim=(0, 1.02))
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    """Run the study on the saved runs; write reports and the settings the app will use."""
    sys.stdout.reconfigure(encoding="utf-8")
    base = project_path("models") / "transformers"
    result = analyse(base)
    reports = project_path("reports")
    (reports / "calibration.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    text = to_markdown(result)
    (reports / "calibration.md").write_text(text, encoding="utf-8")
    plot(result, reports / "calibration_reliability.png")
    print(text)


if __name__ == "__main__":
    main()
