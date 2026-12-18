"""Stage 4: fine-tune MuRIL or XLM-RoBERTa to tell fake from real.

Run with:  python -I -m fnd.train_transformer --model muril --seeds 42 43 44
           python -I -m fnd.train_transformer --aggregate

What "fine-tuning" means: the pretrained model already knows Hindi and English. We add a small
classification layer on top and train the whole network a little (3 passes over our data, tiny
learning rate), so that it learns our task without forgetting its language knowledge.

Choices, in plain words:
  * one custom training loop (no hidden magic): easy to explain and to test;
  * bfloat16 mixed precision: faster, half the memory, same accuracy for this task;
  * class-weighted loss: the classes are 40/60 and 46/54, errors on the rarer class cost more;
  * after every epoch we measure macro-F1 on the VALIDATION split and keep the best epoch;
    the test split and outside datasets are only touched once, at the end;
  * learning rate rises for 6% of the steps and then falls linearly to zero (standard recipe).
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from fnd.build_dataset import load_processed
from fnd.config import load_config, project_path, set_seed
from fnd.evaluate import compute_metrics, group_metrics, truncate_words

OUTSIDE_SETS = {"liar2": "eval_liar2", "xfact_hi": "eval_xfact_hi", "isot": "eval_isot"}


def pick_device() -> torch.device:
    """GPU if there is one, else CPU (CPU works, but fine-tuning would take hours)."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def class_weights(labels: Sequence[int]) -> torch.Tensor:
    """Weight per class = n / (2 * count): the rarer class counts more. Order: [real, fake]."""
    counts = np.bincount(np.asarray(labels, dtype=int), minlength=2).astype(float)
    return torch.tensor(len(labels) / (2.0 * counts), dtype=torch.float32)


def learning_rate_factor(step: int, total_steps: int, warmup_share: float) -> float:
    """1.0 means the full learning rate: linear rise during warm-up, then linear fall to 0."""
    warmup = max(1, int(total_steps * warmup_share))
    if step < warmup:
        return step / warmup
    return max(0.0, (total_steps - step) / max(1, total_steps - warmup))


def encode(tokenizer: Any, texts: Sequence[str], max_length: int) -> list[list[int]]:
    """Text -> list of token ids (cut at max_length tokens)."""
    return tokenizer(list(texts), truncation=True, max_length=max_length)["input_ids"]


def make_batch(ids: Sequence[Sequence[int]], pad_id: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad to the longest text in the batch; the mask says which positions are real tokens."""
    longest = max(len(x) for x in ids)
    padded = torch.full((len(ids), longest), pad_id, dtype=torch.long)
    mask = torch.zeros((len(ids), longest), dtype=torch.long)
    for row, x in enumerate(ids):
        padded[row, : len(x)] = torch.tensor(x, dtype=torch.long)
        mask[row, : len(x)] = 1
    return padded.to(device), mask.to(device)


@torch.no_grad()
def predict_fake_probability(model: torch.nn.Module, ids: Sequence[Sequence[int]], pad_id: int, device: torch.device, batch_size: int) -> np.ndarray:
    """P(fake) for every text, in the original order.

    Texts are processed shortest-first (less padding = faster) and put back in order afterwards.
    """
    model.eval()
    order = np.argsort([len(x) for x in ids], kind="stable")
    out = np.zeros(len(ids), dtype=np.float64)
    for start in range(0, len(ids), batch_size):
        index = order[start : start + batch_size]
        input_ids, mask = make_batch([ids[i] for i in index], pad_id, device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(input_ids=input_ids, attention_mask=mask).logits
        out[index] = torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy()
    return out


def load_model(key: str, device: torch.device) -> tuple[torch.nn.Module, Any]:
    """Load the pinned pretrained weights and tokenizer, with a new 2-class output layer."""
    spec = load_config()["transformers"][key]
    tokenizer = AutoTokenizer.from_pretrained(spec["name"], revision=spec["revision"])
    model = AutoModelForSequenceClassification.from_pretrained(spec["name"], revision=spec["revision"], num_labels=2, dtype=torch.float32)
    return model.to(device), tokenizer


def train_model(
    key: str,
    train: pd.DataFrame,
    val: pd.DataFrame,
    seed: int,
    epochs: int | None = None,
    log: Callable[[str], None] = print,
) -> tuple[torch.nn.Module, Any, list[dict[str, Any]]]:
    """Fine-tune one model; return it with the best epoch's weights loaded, its tokenizer and a history.

    "Best" = highest macro-F1 on `val`. Nothing else is used for choosing.
    """
    cfg = load_config()["training"]
    epochs = cfg["epochs"] if epochs is None else epochs
    device = pick_device()
    set_seed(seed)
    model, tokenizer = load_model(key, device)
    pad_id = tokenizer.pad_token_id
    train_ids, val_ids = encode(tokenizer, train["text"], cfg["max_length"]), encode(tokenizer, val["text"], cfg["max_length"])
    y_train, y_val = train["label"].to_numpy(dtype=int), val["label"].to_numpy(dtype=int)

    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight")
    groups = [
        {"params": [p for n, p in model.named_parameters() if not n.endswith(no_decay)], "weight_decay": cfg["weight_decay"]},
        {"params": [p for n, p in model.named_parameters() if n.endswith(no_decay)], "weight_decay": 0.0},
    ]
    optimiser = torch.optim.AdamW(groups, lr=cfg["learning_rate"])
    batch_size = cfg["batch_size"]
    steps_per_epoch = (len(train_ids) + batch_size - 1) // batch_size
    total_steps = steps_per_epoch * epochs
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimiser, lambda s: learning_rate_factor(s, total_steps, cfg["warmup_share"]))
    loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights(y_train).to(device))
    rng = np.random.RandomState(seed)

    history: list[dict[str, Any]] = []
    best_f1, best_state = -1.0, None
    for epoch in range(1, epochs + 1):
        model.train()
        started, running = time.perf_counter(), 0.0
        order = rng.permutation(len(train_ids))
        for start in range(0, len(order), batch_size):
            index = order[start : start + batch_size]
            input_ids, mask = make_batch([train_ids[i] for i in index], pad_id, device)
            target = torch.tensor(y_train[index], dtype=torch.long, device=device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(input_ids=input_ids, attention_mask=mask).logits
            loss = loss_fn(logits.float(), target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
            scheduler.step()
            optimiser.zero_grad(set_to_none=True)
            running += float(loss.detach()) * len(index)
        scores = predict_fake_probability(model, val_ids, pad_id, device, load_config()["training"]["eval_batch_size"])
        val_f1 = compute_metrics(y_val, (scores >= 0.5).astype(int), scores)["macro_f1"]
        history.append({"epoch": epoch, "train_loss": round(running / len(order), 4), "val_macro_f1": val_f1, "seconds": round(time.perf_counter() - started, 1)})
        log(f"  {key} seed {seed} epoch {epoch}/{epochs}: loss {history[-1]['train_loss']:.4f}  val macro-F1 {val_f1:.4f}  ({history[-1]['seconds']}s)")
        if val_f1 > best_f1:
            best_f1, best_state = val_f1, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    assert best_state is not None
    model.load_state_dict(best_state)
    for entry in history:
        entry["kept"] = entry["val_macro_f1"] == best_f1
    return model, tokenizer, history


def score_frame(model: torch.nn.Module, tokenizer: Any, frame: pd.DataFrame, max_words: int | None = None) -> np.ndarray:
    """P(fake) for the rows of `frame` (optionally using only the first `max_words` words)."""
    cfg = load_config()["training"]
    texts = truncate_words(frame["text"], max_words) if max_words else frame["text"]
    return predict_fake_probability(model, encode(tokenizer, texts, cfg["max_length"]), tokenizer.pad_token_id, pick_device(), cfg["eval_batch_size"])


def free_gpu(*objects: Any) -> None:
    """Release GPU memory between runs."""
    del objects
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_one(key: str, seed: int, data: dict[str, pd.DataFrame], epochs: int | None = None, save_weights: bool = True, tag: str = "") -> dict[str, Any]:
    """Train one model with one seed and evaluate it on every set. Saves metrics, predictions and weights."""
    started = time.perf_counter()
    model, tokenizer, history = train_model(key, data["train"], data["val"], seed, epochs)
    isot_words = load_config()["training"]["outside_isot_words"]
    result: dict[str, Any] = {"model": key, "seed": seed, "history": history, "outside": {}}
    run_name = f"{key}{tag}_seed{seed}"
    out_dir = project_path("models") / "transformers" / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in ("val", "test"):
        frame = data[split]
        score = score_frame(model, tokenizer, frame)
        pred = (score >= 0.5).astype(int)
        result[split] = compute_metrics(frame["label"], pred, score)
        if split == "test":
            result["test_by_language"] = group_metrics(frame, pred, score, "language")
            result["test_by_source"] = group_metrics(frame, pred, score, "source")
            pd.DataFrame({"id": frame["id"], "label": frame["label"], "score": score, "pred": pred}).to_csv(out_dir / "test_predictions.csv", index=False)
    for name in OUTSIDE_SETS:
        if name not in data:
            continue
        frame = data[name]
        score = score_frame(model, tokenizer, frame, isot_words if name == "isot" else None)
        pred = (score >= 0.5).astype(int)
        result["outside"][name] = compute_metrics(frame["label"], pred, score)
        pd.DataFrame({"id": frame["id"], "label": frame["label"], "score": score, "pred": pred}).to_csv(out_dir / f"{name}_predictions.csv", index=False)
    if save_weights:
        model.save_pretrained(out_dir / "weights")
        tokenizer.save_pretrained(out_dir / "weights")
    result["seconds"] = round(time.perf_counter() - started, 1)
    report_dir = project_path("reports") / "transformers"
    report_dir.mkdir(exist_ok=True)
    (report_dir / f"{run_name}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    free_gpu(model)
    return result


def load_data() -> dict[str, pd.DataFrame]:
    """train, val, test and the outside sets (named liar2, xfact_hi, isot) from data/processed."""
    data = {name: load_processed(name) for name in ("train", "val", "test")}
    data.update({short: load_processed(full) for short, full in OUTSIDE_SETS.items()})
    return data


def mean_std(values: Sequence[float]) -> str:
    """'0.912 ± 0.004' (population spread over seeds)."""
    arr = np.asarray(values, dtype=float)
    return f"{arr.mean():.3f} ± {arr.std():.3f}"


def aggregate(report_dir: Path | None = None) -> str:
    """Mean ± spread over seeds for every model, as a markdown table."""
    report_dir = report_dir or project_path("reports") / "transformers"
    runs: dict[str, list[dict[str, Any]]] = {}
    for path in sorted(report_dir.glob("*_seed*.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        if path.stem.startswith(run["model"] + "_seed"):          # main runs only (not LOSO / debug tags)
            runs.setdefault(run["model"], []).append(run)
    columns = [
        ("our test F1", lambda r: r["test"]["macro_f1"]), ("test AUC", lambda r: r["test"]["roc_auc"]),
        ("Hindi F1", lambda r: r["test_by_language"]["hi"]["macro_f1"]), ("English F1", lambda r: r["test_by_language"]["en"]["macro_f1"]),
        ("LIAR2 F1", lambda r: r["outside"]["liar2"]["macro_f1"]), ("LIAR2 AUC", lambda r: r["outside"]["liar2"]["roc_auc"]),
        ("X-Fact recall", lambda r: r["outside"]["xfact_hi"]["recall_fake"]),
        ("ISOT F1", lambda r: r["outside"]["isot"]["macro_f1"]), ("ISOT AUC", lambda r: r["outside"]["isot"]["roc_auc"]),
    ]
    lines = ["# Transformer results", "", "Mean ± spread over seeds. Best epoch chosen on validation macro-F1; everything else is reported once, at the end.", "",
             "| model | seeds | " + " | ".join(name for name, _ in columns) + " |", "|---|---|" + "---|" * len(columns)]
    for key, rs in runs.items():
        lines.append(f"| {key} | {','.join(str(r['seed']) for r in rs)} | " + " | ".join(mean_std([f(r) for r in rs]) for _, f in columns) + " |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    """Command line entry point."""
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", choices=sorted(load_config()["transformers"]))
    parser.add_argument("--seeds", type=int, nargs="*", help="default: the seeds in config.yaml")
    parser.add_argument("--epochs", type=int, help="default: config.yaml")
    parser.add_argument("--limit", type=int, help="use only this many training rows (quick tests); runs are then tagged 'debug'")
    parser.add_argument("--no-save-weights", action="store_true")
    parser.add_argument("--aggregate", action="store_true", help="only build reports/transformer_results.md from finished runs")
    args = parser.parse_args(argv)
    if args.aggregate:
        text = aggregate()
        (project_path("reports") / "transformer_results.md").write_text(text, encoding="utf-8")
        print(text)
        return
    if not args.model:
        parser.error("--model is required (unless --aggregate)")
    data = load_data()
    tag = ""
    if args.limit:
        data["train"] = data["train"].sample(n=min(args.limit, len(data["train"])), random_state=0)
        data["val"] = data["val"].head(args.limit)
        data["test"] = data["test"].head(args.limit)
        for name in OUTSIDE_SETS:
            data[name] = data[name].head(args.limit)
        tag = "-debug"
    for seed in args.seeds or load_config()["training"]["seeds"]:
        r = run_one(args.model, seed, data, args.epochs, save_weights=not args.no_save_weights, tag=tag)
        liar, isot = r["outside"]["liar2"].get("macro_f1"), r["outside"]["isot"].get("macro_f1")   # None if a set has one class only
        print(f"DONE {args.model} seed {seed}: test macro-F1 {r['test'].get('macro_f1')}  LIAR2 {liar}  ISOT {isot}  ({r['seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
