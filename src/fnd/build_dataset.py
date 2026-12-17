"""Stage 2: turn the raw datasets into clean train / validation / test sets.

Run with:  python -I -m fnd.build_dataset

Steps, in this order (each one counts the rows it removes, see reports/dataset_summary.md):
  1. select     keep only the usable rows of each training dataset (see `select_rows`)
  2. clean      remove links, handles, fact-check prefixes, broken characters (fnd.clean)
  3. filter     keep texts of 3-150 words that are really in the dataset's language
  4. leaks      drop any training text that also occurs in a test dataset
  5. duplicates drop repeated texts; drop texts that carry both labels
  6. cap        at most CAP_PER_GROUP texts per (language, source, label)
  7. split      70/15/15, stratified by (language, source, label), fixed seed

The evaluation-only datasets (LIAR2, X-Fact Hindi, ISOT) get steps 2 and 5 but are never
split or trained on.
"""

from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from fnd.clean import clean_text
from fnd.config import PROJECT_ROOT, load_config, project_path
from fnd.data.loaders import load_view
from fnd.langid import is_english, is_hindi
from fnd.text import normalise_text

TRAIN_PRIORITY = ("constraint_hi", "constraint_en", "claimreview", "bsakash_real", "ifnd")  # earlier wins a duplicate
EVAL_VIEWS = ("liar2", "xfact_hi", "isot")
EXCLUDED_ORIGINS = {"claimreview": {"politifact.com"}}  # its statements overlap with LIAR2
MIN_WORDS, MAX_WORDS = 3, 150
CAP_PER_GROUP = 6000
SPLIT_SHARES = {"train": 0.70, "val": 0.15, "test": 0.15}
OUT_COLUMNS = ["id", "text", "label", "language", "source", "origin", "split"]
GROUP = ["language", "source", "label"]


@dataclass
class BuildResult:
    """Everything the build produces."""

    splits: dict[str, pd.DataFrame]
    evals: dict[str, pd.DataFrame]
    funnel: dict[str, dict[str, int]] = field(default_factory=dict)


def select_rows(name: str, df: pd.DataFrame) -> pd.DataFrame:
    """Keep the usable rows of a *training* dataset.

    * claimreview: Hindi and English only, labelled, and not from politifact.com
    * ifnd: only the real half (its "fake" half is fact-check headlines: rejected)
    * everything else: rows that have a label
    """
    if name == "ifnd":
        return df[df["label"] == 0]
    df = df[df["label"].notna()]
    if name == "claimreview":
        df = df[df["language"].isin(["hi", "en"])]
    return df[~df["origin"].isin(EXCLUDED_ORIGINS.get(name, set()))]


def _note(funnel: dict[str, dict[str, int]], step: str, sources: pd.Series) -> None:
    """Record how many rows each source has after `step`."""
    for source, n in sources.value_counts().items():
        funnel.setdefault(str(source), {})[step] = int(n)


def _clean_and_key(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["text"] = df["text"].map(clean_text)
    df["key"] = df["text"].map(normalise_text)
    return df[df["text"] != ""]


def _right_length_and_language(df: pd.DataFrame) -> pd.DataFrame:
    """3-150 words, and really Hindi (not Marathi/Nepali) or really English (not Spanish/French/...)."""
    words = df["text"].str.split().str.len()
    hindi = df["language"] == "hi"
    in_language = (hindi & df["text"].map(is_hindi)) | (~hindi & df["text"].map(is_english))
    return df[words.between(MIN_WORDS, MAX_WORDS) & in_language]


def _drop_duplicates_and_conflicts(df: pd.DataFrame, priority: tuple[str, ...]) -> pd.DataFrame:
    """Drop every text that carries both labels, then keep one copy of each remaining text.

    When a text appears in several datasets, the copy from the earliest one in `priority` is kept.
    """
    conflict = df.groupby("key")["label"].transform("nunique") > 1
    ranked = df.assign(_rank=df["source"].map({s: i for i, s in enumerate(priority)}))
    rest = ranked[~conflict].sort_values("_rank", kind="stable")
    return rest[~rest["key"].duplicated()].drop(columns="_rank")


def _split(df: pd.DataFrame, seed: int) -> dict[str, pd.DataFrame]:
    """70/15/15 within every (language, source, label) group, so each split has the same mix."""
    rng = np.random.default_rng(seed)
    parts: dict[str, list[pd.DataFrame]] = {name: [] for name in SPLIT_SHARES}
    for _, group in df.sort_values("key").groupby(GROUP, sort=True):
        shuffled = group.iloc[rng.permutation(len(group))]
        n_train = int(round(SPLIT_SHARES["train"] * len(group)))
        n_val = int(round(SPLIT_SHARES["val"] * len(group)))
        parts["train"].append(shuffled.iloc[:n_train])
        parts["val"].append(shuffled.iloc[n_train : n_train + n_val])
        parts["test"].append(shuffled.iloc[n_train + n_val :])
    return {name: pd.concat(chunks).sort_values("key") for name, chunks in parts.items()}


def _finish(df: pd.DataFrame, split: str) -> pd.DataFrame:
    """Final tidy table: plain ints, stable ids, fixed column order."""
    out = df.assign(
        label=df["label"].astype(int),
        split=split,
        id=df["source"] + "-" + df["key"].map(lambda k: hashlib.sha1(k.encode("utf-8")).hexdigest()[:10]),
        origin=df["origin"].fillna(""),
    )
    return out[OUT_COLUMNS].reset_index(drop=True)


def build(frames: dict[str, pd.DataFrame], seed: int) -> BuildResult:
    """Run all steps on already-loaded datasets (`frames` maps view name -> table)."""
    funnel: dict[str, dict[str, int]] = {}
    result = BuildResult(splits={}, evals={}, funnel=funnel)

    # ---- the evaluation datasets: used to find leaks, and cleaned for later testing
    leak_keys: set[str] = set()
    for name in EVAL_VIEWS:
        raw = frames[name]
        leak_keys |= set(raw["text"].map(normalise_text)) | set(raw["text"].map(clean_text).map(normalise_text))
        evaluation = _clean_and_key(raw[raw["label"].notna()])
        if name == "xfact_hi":
            evaluation = _right_length_and_language(evaluation)
        result.evals[name] = _finish(_drop_duplicates_and_conflicts(evaluation, (name,)), "eval")
    leak_keys.discard("")

    # ---- the training datasets
    prepared = []
    for name in TRAIN_PRIORITY:
        selected = select_rows(name, frames[name])
        _note(funnel, "1 selected", selected["source"])
        cleaned = _clean_and_key(selected)
        filtered = _right_length_and_language(cleaned)
        _note(funnel, "3 after clean + length/language filter", filtered["source"])
        prepared.append(filtered)
    pool = pd.concat(prepared, ignore_index=True)

    pool = pool[~pool["key"].isin(leak_keys)]
    _note(funnel, "4 after removing test-set texts", pool["source"])

    pool = _drop_duplicates_and_conflicts(pool, TRAIN_PRIORITY)
    _note(funnel, "5 after removing duplicates and conflicts", pool["source"])

    pool = pd.concat(
        [g.sort_values("key").sample(min(len(g), CAP_PER_GROUP), random_state=seed) for _, g in pool.groupby(GROUP)]
    )
    _note(funnel, "6 after cap", pool["source"])

    for name, part in _split(pool, seed).items():
        result.splits[name] = _finish(part, name)
    return result


# ------------------------------------------------------------------ files ---


def sha256_of_file(path: Path) -> str:
    """SHA-256 fingerprint of a file."""
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def load_processed(name: str) -> pd.DataFrame:
    """Read data/processed/<name>.csv (train, val, test, eval_liar2, ...)."""
    path = project_path("processed") / f"{name}.csv"
    return pd.read_csv(path, dtype={"text": str, "origin": str}, keep_default_na=False, encoding="utf-8")


def summarise(result: BuildResult) -> dict:
    """Counts for the report."""
    def counts(df: pd.DataFrame) -> dict:
        table = df.groupby(["language", "source", "label"]).size()
        return {f"{lang}/{src}/{'fake' if lab else 'real'}": int(n) for (lang, src, lab), n in table.items()}

    return {
        "funnel": result.funnel,
        "splits": {name: {"rows": len(df), "by_group": counts(df)} for name, df in result.splits.items()},
        "evals": {name: {"rows": len(df), "by_group": counts(df)} for name, df in result.evals.items()},
    }


def to_markdown(summary: dict, seed: int, hashes: dict[str, str]) -> str:
    """Readable report."""
    steps = sorted({s for per in summary["funnel"].values() for s in per})
    lines = ["# Dataset build summary", "", f"Seed {seed}. Cap {CAP_PER_GROUP} per (language, source, label). Generated by `python -I -m fnd.build_dataset`.", "",
             "## Rows left in each source after each step", "", "| source | " + " | ".join(steps) + " |", "|---|" + "---|" * len(steps)]
    for source in TRAIN_PRIORITY:
        per = summary["funnel"].get(source, {})
        lines.append(f"| {source} | " + " | ".join(str(per.get(s, 0)) for s in steps) + " |")
    lines += ["", "## Final sets", "", "| set | language | label | rows |", "|---|---|---|---|"]
    for group in ("splits", "evals"):
        for name, info in summary[group].items():
            totals: dict[tuple[str, str], int] = {}
            for key, n in info["by_group"].items():
                lang, _, label = key.split("/")
                totals[(lang, label)] = totals.get((lang, label), 0) + n
            for (lang, label), n in sorted(totals.items()):
                lines.append(f"| {name} | {lang} | {label} | {n} |")
    lines += ["", "## Per source in the training split", "", "| language/source/label | rows |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in summary["splits"]["train"]["by_group"].items()]
    lines += ["", "## File fingerprints (SHA-256)", ""] + [f"- `{n}`: {h}" for n, h in hashes.items()]
    return "\n".join(lines) + "\n"


def main() -> None:
    """Load everything, build, and write data/processed/*.csv and the reports."""
    sys.stdout.reconfigure(encoding="utf-8")
    seed = load_config()["seed"]
    raw_dir, out_dir, reports = project_path("raw"), project_path("processed"), project_path("reports")
    frames = {name: load_view(name, raw_dir) for name in (*TRAIN_PRIORITY, *EVAL_VIEWS)}
    result = build(frames, seed)

    hashes = {}
    for name, df in {**result.splits, **{f"eval_{k}": v for k, v in result.evals.items()}}.items():
        path = out_dir / f"{name}.csv"
        df.to_csv(path, index=False, encoding="utf-8")
        hashes[f"{name}.csv"] = sha256_of_file(path)
        print(f"wrote {path.relative_to(PROJECT_ROOT)}: {len(df)} rows")
    summary = summarise(result) | {"seed": seed, "sha256": hashes}
    (reports / "dataset_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (reports / "dataset_summary.md").write_text(to_markdown(summary, seed, hashes), encoding="utf-8")
    print("Saved reports/dataset_summary.md")


if __name__ == "__main__":
    main()
