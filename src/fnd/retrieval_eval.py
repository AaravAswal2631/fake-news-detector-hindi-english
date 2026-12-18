"""How trustworthy are the search matches? A human-judged check (one rater: the author of the code).

There is no ready-made answer key for "is this the same claim?", so we sample query/match pairs across similarity
bands and judge each pair by hand:
  same            the match is the SAME specific claim as the query (same assertion about the same thing)
  same_event      the same event or topic, but the claim itself is different (for example a real news report of an event
                  next to a debunked rumour about that event). NOT counted as correct.
  different       anything else.
Queries are test-split texts of the four sources that are NOT in the search index (social-media posts and headlines).

Run with:  python -I -m fnd.retrieval_eval sample    (writes reports/retrieval_pairs.json and reports/retrieval_coverage.json)
           python -I -m fnd.retrieval_eval report    (reads reports/retrieval_judgements.json, writes reports/retrieval_eval.md)
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

import pandas as pd

from fnd.build_dataset import load_processed
from fnd.config import project_path
from fnd.retrieval import FactCheckIndex

BANDS = [(0.30, 0.40), (0.40, 0.50), (0.50, 0.60), (0.60, 0.70), (0.70, 0.85), (0.85, 1.01)]
QUERY_SOURCES = ("constraint_hi", "constraint_en", "ifnd", "bsakash_real")
THRESHOLDS = (0.5, 0.6, 0.7)


def best_matches(index: FactCheckIndex, frame: pd.DataFrame) -> pd.DataFrame:
    """The single best match (any similarity) for every text of `frame`.

    A query that is word for word a claim in the index is not matched to itself (conservative: real copies would be easy matches).
    """
    rows = []
    for r in frame.itertuples():
        top = index.search(r.text, k=1, min_similarity=0.0, exclude_exact=True)
        rows.append({"source": r.source, "language": r.language, "query": r.text, "similarity": top[0].similarity if top else 0.0,
                     "match": top[0].claim if top else "", "rating": top[0].rating if top else "", "url": top[0].url if top else ""})
    return pd.DataFrame(rows)


def sample_pairs(best: pd.DataFrame, per_band: int = 7, seed: int = 1) -> list[dict[str, Any]]:
    """Up to `per_band` pairs per (language, similarity band), in a fixed order."""
    out: list[dict[str, Any]] = []
    for language in ("en", "hi"):
        for low, high in BANDS:
            part = best[(best["language"] == language) & (best["similarity"] >= low) & (best["similarity"] < high)]
            for r in part.sample(min(per_band, len(part)), random_state=seed).itertuples():
                out.append({"band": f"{language} {low:.2f}-{high:.2f}", "similarity": r.similarity, "source": r.source, "query": r.query[:200],
                            "match": r.match[:200], "rating": r.rating[:40], "judgement": ""})
    return out


def coverage(best: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Share of texts of each source whose best match reaches each threshold."""
    return {src: {f">={t}": round(float((g["similarity"] >= t).mean()), 4) for t in THRESHOLDS} | {"n": len(g)} for src, g in best.groupby("source")}


def precision_table(judgements: list[dict[str, Any]]) -> dict[str, tuple[int, int, int]]:
    """band -> (same-claim count, same-event count, pairs judged)."""
    table: dict[str, list[int]] = {}
    for j in judgements:
        if j["judgement"] not in {"same", "same_event", "different"}:
            raise ValueError(f"unjudged or invalid pair in band {j['band']}: {j['judgement']!r}")
        row = table.setdefault(j["band"], [0, 0, 0])
        row[0] += j["judgement"] == "same"
        row[1] += j["judgement"] == "same_event"
        row[2] += 1
    return {band: (a, b, n) for band, (a, b, n) in table.items()}


def to_markdown(table: dict[str, tuple[int, int, int]], cover: dict[str, Any]) -> str:
    """The report."""
    lines = ["# Are the search matches the same claim?", "",
             "Hand-judged by one rater (the code's author), so treat the numbers as a careful sample and not as a benchmark. "
             "`same` = the same specific claim; `same event` = same event, different claim (counted as wrong).", "",
             "| similarity band | judged | same claim | same event only | precision (same claim) |", "|---|---|---|---|---|"]
    for band, (same, event, n) in table.items():
        lines.append(f"| {band} | {n} | {same} | {event} | {same / n:.0%} |")
    for low in (0.6, 0.7):
        pairs = [(a, n) for band, (a, _, n) in table.items() if float(band.split()[1].split("-")[0]) >= low - 1e-9 for a in [a]]
        same, n = sum(a for a, _ in pairs), sum(n for _, n in pairs)
        lines.append(f"\nAt similarity >= {low}: {same} of {n} judged matches were the same claim ({same / n:.0%}).")
    lines += ["", "## How often does a text get a match at all?", "", "Share of test-split texts (not in the index) whose best match reaches the threshold.", "",
              "| source | texts | >= 0.5 | >= 0.6 | >= 0.7 |", "|---|---|---|---|---|"]
    for src, c in cover.items():
        lines.append(f"| {src} | {c['n']} | {c['>=0.5']:.1%} | {c['>=0.6']:.1%} | {c['>=0.7']:.1%} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    """Command line."""
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=["sample", "report"])
    args = parser.parse_args(argv)
    reports = project_path("reports")
    if args.command == "sample":
        test = load_processed("test")
        best = best_matches(FactCheckIndex.load(), test[test["source"].isin(QUERY_SOURCES)])
        (reports / "retrieval_pairs.json").write_text(json.dumps(sample_pairs(best), indent=1, ensure_ascii=False), encoding="utf-8")
        (reports / "retrieval_coverage.json").write_text(json.dumps(coverage(best), indent=1), encoding="utf-8")
        print("wrote reports/retrieval_pairs.json (fill in each 'judgement') and retrieval_coverage.json")
        return
    judgements = json.loads((reports / "retrieval_judgements.json").read_text(encoding="utf-8"))
    cover = json.loads((reports / "retrieval_coverage.json").read_text(encoding="utf-8"))
    text = to_markdown(precision_table(judgements), cover)
    (reports / "retrieval_eval.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
