"""Evaluation helpers for the search. CPU only."""

from __future__ import annotations

import pandas as pd
import pytest

from fnd import retrieval_eval as re_


def best() -> pd.DataFrame:
    sims = [0.33, 0.35, 0.45, 0.55, 0.65, 0.72, 0.9, 0.95]
    return pd.DataFrame({"source": ["a"] * 4 + ["b"] * 4, "language": "en", "query": [f"q{i}" for i in range(8)], "similarity": sims,
                         "match": [f"m{i}" for i in range(8)], "rating": "False", "url": "https://x"})


def test_sample_pairs_stays_inside_each_band_and_is_repeatable() -> None:
    a, b = re_.sample_pairs(best(), per_band=1), re_.sample_pairs(best(), per_band=1)
    assert a == b and len(a) == 6                      # bands 0.30-0.40 (2 candidates, 1 picked), 0.40-0.50, 0.50-0.60, 0.60-0.70, 0.70-0.85, 0.85+
    for pair in a:
        low, high = (float(x) for x in pair["band"].split()[1].split("-"))
        assert low <= pair["similarity"] < high


def test_coverage_counts_the_share_reaching_each_threshold() -> None:
    c = re_.coverage(best())
    assert c["a"]["n"] == 4 and c["a"][">=0.5"] == 0.25 and c["b"][">=0.7"] == 0.75 and c["b"][">=0.6"] == 1.0


def test_precision_table_and_report() -> None:
    judgements = [
        {"band": "en 0.60-0.70", "judgement": "same"}, {"band": "en 0.60-0.70", "judgement": "different"},
        {"band": "en 0.70-0.85", "judgement": "same"}, {"band": "en 0.70-0.85", "judgement": "same_event"},
    ]
    table = re_.precision_table(judgements)
    assert table == {"en 0.60-0.70": (1, 0, 2), "en 0.70-0.85": (1, 1, 2)}
    text = re_.to_markdown(table, {"a": {"n": 4, ">=0.5": 0.25, ">=0.6": 0.25, ">=0.7": 0.0}})
    assert "| en 0.60-0.70 | 2 | 1 | 0 | 50% |" in text and "At similarity >= 0.6: 2 of 4" in text and "At similarity >= 0.7: 1 of 2" in text


def test_unjudged_pairs_are_rejected() -> None:
    with pytest.raises(ValueError, match="unjudged"):
        re_.precision_table([{"band": "en 0.30-0.40", "judgement": ""}])


def test_the_saved_hand_judgements_are_complete_and_consistent() -> None:
    import json

    from fnd.config import project_path

    path = project_path("reports") / "retrieval_judgements.json"
    if not path.exists():
        pytest.skip("no saved judgements")
    judgements = json.loads(path.read_text(encoding="utf-8"))
    table = re_.precision_table(judgements)                       # raises if any pair is unjudged
    assert sum(n for _, _, n in table.values()) == len(judgements) >= 60
