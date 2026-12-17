"""Stage 1: measure the quality of every dataset before we trust it.

Run with:  python -I -m fnd.audit            (all datasets)
           python -I -m fnd.audit isot ifnd  (some of them)

Writes reports/data_audit.json (everything) and reports/data_audit.md (tables).
Nothing here changes the data; it only measures it.
"""

from __future__ import annotations

import argparse
import itertools
import json
import re
import sys
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from fnd.config import PROJECT_ROOT, load_config, project_path
from fnd.data.loaders import VIEWS, load_view
from fnd.text import TOKEN_PATTERN, has_debunk_word, normalise_text, script_shares, starts_with_debunk_prefix

MIN_PER_CLASS = 200        # smaller classes are too small for the shortcut/word tests
MAX_ROWS_FOR_MODELS = 20000  # sample size for the quick models (keeps the audit fast)
_URL = re.compile(r"https?://|www\.", re.IGNORECASE)
_SOCIAL = re.compile(r"[@#]\w")


def _pct(mask: pd.Series | np.ndarray) -> float:
    """Percentage of True values (0 for an empty input)."""
    values = np.asarray(mask, dtype=float)
    return round(100 * float(values.mean()), 1) if len(values) else 0.0


def _quantiles(words: pd.Series) -> list[int]:
    return [int(q) for q in np.percentile(words, [10, 50, 90])] if len(words) else [0, 0, 0]


def style_features(texts: pd.Series) -> pd.DataFrame:
    """Simple writing-style numbers (length, links, capitals, punctuation).

    A model given ONLY these has no idea what the text means. If it still separates
    fake from real, the dataset has a shortcut the real models could also exploit.
    """
    s = texts.astype(str)
    chars = s.str.len().clip(lower=1)
    letters = s.str.count(r"[A-Za-z]").clip(lower=1)
    return pd.DataFrame(
        {
            "log_chars": np.log1p(chars),
            "log_words": np.log1p(s.str.split().str.len()),
            "has_url": s.str.contains(_URL).astype(float),
            "social_marks": s.str.count(_SOCIAL).clip(upper=5).astype(float),
            "digit_share": s.str.count(r"\d") / chars,
            "upper_share": s.str.count(r"[A-Z]") / letters,
            "punct_share": s.str.count(r"[^\w\s]") / chars,
            "questions": s.str.count(r"\?").clip(upper=3).astype(float),
            "exclaims": s.str.count("!").clip(upper=3).astype(float),
            "ends_sentence": s.str.rstrip().str[-1:].isin([".", "।"]).astype(float),
        }
    )


def _labelled_dedup(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Labelled rows, one per distinct text (normalised), sampled down if large."""
    labelled = df[df["label"].notna()].copy()
    labelled["key"] = labelled["text"].map(normalise_text)
    labelled = labelled[labelled["key"].str.len() > 0].drop_duplicates("key")
    if len(labelled) > MAX_ROWS_FOR_MODELS:
        labelled = labelled.sample(MAX_ROWS_FOR_MODELS, random_state=seed)
    return labelled


def _enough_classes(frame: pd.DataFrame) -> bool:
    counts = frame["label"].value_counts()
    return len(counts) == 2 and int(counts.min()) >= MIN_PER_CLASS


def shortcut_auc(df: pd.DataFrame, seed: int) -> float | None:
    """ROC-AUC of a model that sees only writing style (0.5 = no clue, 1.0 = perfect)."""
    frame = _labelled_dedup(df, seed)
    if not _enough_classes(frame):
        return None
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    folds = StratifiedKFold(5, shuffle=True, random_state=seed)
    scores = cross_val_score(model, style_features(frame["text"]), frame["label"].astype(int), cv=folds, scoring="roc_auc")
    return round(float(scores.mean()), 3)


def top_words(df: pd.DataFrame, seed: int, k: int = 8) -> dict[str, list[str]] | None:
    """Words the label depends on most. Publisher names or "fact check" here = leakage."""
    frame = _labelled_dedup(df, seed)
    if not _enough_classes(frame):
        return None
    vectoriser = TfidfVectorizer(token_pattern=TOKEN_PATTERN, min_df=5, max_features=50000, sublinear_tf=True)
    matrix = vectoriser.fit_transform(frame["text"])
    model = LogisticRegression(max_iter=1000, class_weight="balanced").fit(matrix, frame["label"].astype(int))
    vocab = np.array(vectoriser.get_feature_names_out())
    order = np.argsort(model.coef_[0])
    return {"fake": vocab[order[::-1][:k]].tolist(), "real": vocab[order[:k]].tolist()}


def origin_purity(df: pd.DataFrame, min_rows: int = 20) -> dict[str, float | int] | None:
    """How well does the publisher/site alone predict the label? (1.0 = perfectly.)

    A value near 1.0 means a model could learn "which website" instead of "fake or
    real". Only sites with at least `min_rows` labelled rows are counted.
    """
    labelled = df[df["label"].notna() & df["origin"].notna()]
    if labelled.empty:
        return None
    table = labelled.groupby("origin")["label"].agg(["size", lambda s: max(s.mean(), 1 - s.mean())])
    table.columns = ["n", "majority"]
    big = table[table["n"] >= min_rows]
    if big.empty:
        return None
    return {
        "purity": round(float((big["n"] * big["majority"]).sum() / big["n"].sum()), 3),
        "coverage_pct": round(100 * float(big["n"].sum() / len(labelled)), 1),
        "n_origins": int(len(big)),
    }


def top_origins(df: pd.DataFrame, k: int = 5) -> dict[str, dict[str, int]]:
    """Most common origins for each label."""
    result: dict[str, dict[str, int]] = {}
    for label, name in ((1, "fake"), (0, "real")):
        counts = df.loc[(df["label"] == label) & df["origin"].notna(), "origin"].value_counts().head(k)
        if len(counts):
            result[name] = {str(o): int(c) for o, c in counts.items()}
    return result


def _group_profile(group: pd.DataFrame) -> dict[str, Any]:
    text = group["text"]
    words = text.str.split().str.len().fillna(0).astype(float)
    shares = text.str[:500].map(script_shares)  # the first 500 characters are enough to tell the script
    return {
        "n": int(len(group)),
        "words_p10_p50_p90": _quantiles(words),
        "devanagari_pct": _pct(shares.map(lambda s: s["devanagari"] >= 0.5)),
        "url_pct": _pct(text.str.contains(_URL)),
        "handle_or_hashtag_pct": _pct(text.str.contains(_SOCIAL)),
        "debunk_word_pct": _pct(text.map(has_debunk_word)),
        "debunk_prefix_pct": _pct(text.map(starts_with_debunk_prefix)),
        "all_caps_word_pct": _pct(text.str.contains(r"\b[A-Z]{4,}\b")),
        "broken_char_pct": _pct(text.str.contains("�")),  # U+FFFD: a character lost in a bad conversion
        "empty_pct": _pct(text.str.strip().eq("")),
    }


def profile(df: pd.DataFrame, seed: int) -> dict[str, Any]:
    """Everything we measure about one dataset."""
    keys = df["text"].map(normalise_text)
    nonempty = keys.str.len() > 0
    out: dict[str, Any] = {
        "rows": int(len(df)),
        "empty_text": int((~nonempty).sum()),
        "labels": {k: int(v) for k, v in df["label"].map({1: "fake", 0: "real"}).fillna("unlabelled").value_counts().items()},
        "languages": {k: int(v) for k, v in df["language"].value_counts().items()},
        "exact_duplicate_rows": int(df["text"].duplicated().sum()),
        "near_duplicate_rows": int(keys[nonempty].duplicated().sum()),
        "replacement_char_rows": int(df["text"].str.contains("�").sum()),
    }
    labelled = df["label"].notna() & nonempty
    conflict = df[labelled].assign(key=keys[labelled]).groupby("key")["label"].nunique()
    out["same_text_both_labels"] = int((conflict > 1).sum())

    # Break the numbers down by label; if the dataset has no label, by its raw label.
    by = "label" if df["label"].notna().any() else "raw_label"
    names = {1: "fake", 0: "real"}
    out["by_group"] = {
        str(names.get(g, g)): _group_profile(part) for g, part in df[df[by].notna()].groupby(by)
    }
    if df["label"].isna().all() and df["raw_label"].isna().all():
        out["by_group"] = {"all": _group_profile(df)}
    out["style_only_auc"] = shortcut_auc(df, seed)
    out["top_words"] = top_words(df, seed)
    out["origin_purity"] = origin_purity(df)
    out["top_origins"] = top_origins(df)
    return out


def overlap(frames: dict[str, pd.DataFrame]) -> list[dict[str, Any]]:
    """Texts that appear in two different datasets (a leak between train and test).

    `where` shows which origins (sites) in each dataset the shared texts come from.
    """
    keys = {name: frame["text"].map(normalise_text) for name, frame in frames.items()}
    keysets = {name: set(k[k.str.len() >= 8]) for name, k in keys.items()}
    rows = []
    for a, b in itertools.combinations(keysets, 2):
        shared = keysets[a] & keysets[b]
        if not shared:
            continue
        where = {}
        for name in (a, b):
            if "origin" not in frames[name]:
                continue
            origins = frames[name].loc[keys[name].isin(shared), "origin"].dropna()
            if len(origins):
                where[name] = {str(o): int(c) for o, c in origins.value_counts().head(3).items()}
        rows.append({"a": a, "b": b, "shared_texts": len(shared), "where": where})
    return sorted(rows, key=lambda r: -r["shared_texts"])


def run_audit(names: list[str] | None = None) -> dict[str, Any]:
    """Audit the named datasets (default all) and return the results."""
    seed = load_config()["seed"]
    raw_dir = project_path("raw")
    results: dict[str, Any] = {"seed": seed, "datasets": {}}
    frames: dict[str, pd.DataFrame] = {}
    for name in names or list(VIEWS):
        view = VIEWS[name]
        print(f"auditing {name} ...", flush=True)
        frame = load_view(name, raw_dir)
        results["datasets"][name] = {"role": view.role, "source": view.source, **profile(frame, seed)}
        if view.role != "evidence":
            frames[name] = frame
    results["overlap_between_datasets"] = overlap(frames)
    return results


def audit_cleaned(split: str = "train") -> dict[str, Any]:
    """Run the same shortcut tests on the cleaned training data (all / Hindi / English).

    Also records how well the *source* of a text alone predicts its label, because in the
    cleaned data fake and real come mostly from different datasets.
    """
    from fnd.build_dataset import load_processed  # imported here: build_dataset does not need audit

    seed = load_config()["seed"]
    data = load_processed(split)
    data["label"] = pd.array(data["label"], dtype="Int8")
    data["origin"] = data["origin"].replace("", None)
    data["raw_label"] = None
    data["orig_split"] = None
    results: dict[str, Any] = {"seed": seed, "datasets": {}, "overlap_between_datasets": [], "source_composition": {}}
    for scope, part in (("all", data), ("hi", data[data["language"] == "hi"]), ("en", data[data["language"] == "en"])):
        print(f"auditing cleaned {split}/{scope} ...", flush=True)
        results["datasets"][f"{split}/{scope}"] = {"role": "cleaned", "source": split, **profile(part, seed)}
        table = part.groupby(["source", "label"]).size().unstack(fill_value=0)
        sources = part.assign(origin=part["source"])
        purity = origin_purity(sources, min_rows=1)
        results["source_composition"][scope] = {
            "fake_share_by_source": {s: round(float(r.get(1, 0) / (r.get(0, 0) + r.get(1, 0))), 3) for s, r in table.iterrows()},
            "rows_by_source": {s: int(r.sum()) for s, r in table.iterrows()},
            "source_purity": purity["purity"] if purity else None,
        }
    return results


def _fmt(value: Any) -> str:
    return "-" if value is None else str(value)


def to_markdown(audit: dict[str, Any]) -> str:
    """Readable tables for the report."""
    d = audit["datasets"]
    lines = ["# Data audit", "", f"Seed {audit['seed']}. Generated by `python -I -m fnd.audit`.", "",
             "## 1. Size and cleanliness", "",
             "| dataset | role | rows | fake | real | unlabelled | empty | exact dup | near dup | same text, both labels | broken chars |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for n, p in d.items():
        lab = p["labels"]
        lines.append(f"| {n} | {p['role']} | {p['rows']} | {lab.get('fake', 0)} | {lab.get('real', 0)} | {lab.get('unlabelled', 0)} | "
                     f"{p['empty_text']} | {p['exact_duplicate_rows']} | {p['near_duplicate_rows']} | {p['same_text_both_labels']} | {p['replacement_char_rows']} |")
    lines += ["", "## 2. Clues a model could cheat on (per label)", "",
              "debunk words = words like fake / false / viral / दावा / फर्जी. A big gap between labels means the label is partly *how the text was written*, not whether it is true.", "",
              "| dataset | label | rows | words p10/p50/p90 | Devanagari % | URL % | @ or # % | debunk words % | starts \"Fact check\" % | ALL-CAPS word % | broken char % | empty % |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for n, p in d.items():
        for g, s in p["by_group"].items():
            q = "/".join(map(str, s["words_p10_p50_p90"]))
            lines.append(f"| {n} | {g} | {s['n']} | {q} | {s['devanagari_pct']} | {s['url_pct']} | {s['handle_or_hashtag_pct']} | {s['debunk_word_pct']} | {s['debunk_prefix_pct']} | {s['all_caps_word_pct']} | {s['broken_char_pct']} | {s['empty_pct']} |")
    lines += ["", "## 3. Shortcut tests", "",
              "**style-only AUC**: ROC-AUC of a model that sees only length, links, capitals and punctuation (0.5 = no clue). **origin purity**: how well the website/publisher alone predicts the label (1.0 = perfectly).", "",
              "| dataset | style-only AUC | origin purity | origin coverage % | distinct origins |", "|---|---|---|---|---|"]
    for n, p in d.items():
        o = p["origin_purity"] or {}
        lines.append(f"| {n} | {_fmt(p['style_only_auc'])} | {_fmt(o.get('purity'))} | {_fmt(o.get('coverage_pct'))} | {_fmt(o.get('n_origins'))} |")
    lines += ["", "## 4. Words the label depends on most", "", "| dataset | pushes towards FAKE | pushes towards REAL |", "|---|---|---|"]
    for n, p in d.items():
        if p["top_words"]:
            lines.append(f"| {n} | {', '.join(p['top_words']['fake'])} | {', '.join(p['top_words']['real'])} |")
    lines += ["", "## 5. Most common origins", "", "| dataset | label | top origins (rows) |", "|---|---|---|"]
    for n, p in d.items():
        for label, counts in p["top_origins"].items():
            lines.append(f"| {n} | {label} | {', '.join(f'{k} ({v})' for k, v in counts.items())} |")
    if audit.get("source_composition"):
        lines += ["", "## 5b. How much does the source alone give away?", "",
                  "source purity = accuracy of guessing the label from the dataset a text came from (0.5 would be no clue).", "",
                  "| scope | source purity | fake share by source (rows) |", "|---|---|---|"]
        for scope, c in audit["source_composition"].items():
            parts = ", ".join(f"{s}: {c['fake_share_by_source'][s]:.0%} ({c['rows_by_source'][s]})" for s in c["rows_by_source"])
            lines.append(f"| {scope} | {_fmt(c['source_purity'])} | {parts} |")
    lines += ["", "## 6. Same text in two datasets (train/test leak risk)", ""]
    if audit["overlap_between_datasets"]:
        lines += ["| dataset A | dataset B | shared texts | where they come from |", "|---|---|---|---|"]
        for r in audit["overlap_between_datasets"]:
            where = "; ".join(f"{n}: " + ", ".join(f"{o} ({c})" for o, c in w.items()) for n, w in r["where"].items())
            lines.append(f"| {r['a']} | {r['b']} | {r['shared_texts']} | {where or '-'} |")
    else:
        lines.append("No text appears in more than one dataset.")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point."""
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="*", help=f"any of: {', '.join(VIEWS)} (default: all)")
    parser.add_argument("--cleaned", action="store_true", help="audit the cleaned training split instead (needs fnd.build_dataset first)")
    args = parser.parse_args(argv)
    out = project_path("reports")
    if args.cleaned:
        audit = audit_cleaned()
        (out / "train_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
        (out / "train_audit.md").write_text(to_markdown(audit).replace("# Data audit", "# Audit of the cleaned training split", 1), encoding="utf-8")
        print("Saved reports/train_audit.md and train_audit.json")
        return
    unknown = [n for n in args.datasets if n not in VIEWS]
    if unknown:
        sys.exit(f"Unknown dataset(s): {unknown}")
    audit = run_audit(args.datasets or None)
    (out / "data_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "data_audit.md").write_text(to_markdown(audit), encoding="utf-8")
    print(f"Saved {(out / 'data_audit.md').relative_to(PROJECT_ROOT)} and data_audit.json")


if __name__ == "__main__":
    main()
