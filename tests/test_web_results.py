"""Results page data: built from report files, tolerant of missing ones."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from fnd.config import project_path
from fnd.web import results as rs


def write(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def metrics(f1: float) -> dict:
    return {"macro_f1": f1, "roc_auc": f1 + 0.01}


def classical_entry(f1: float) -> dict:
    return {"test": metrics(f1), "test_by_language": {"hi": metrics(f1 - 0.02), "en": metrics(f1 + 0.02)},
            "outside": {"liar2": metrics(0.57), "isot": metrics(0.40), "xfact_hi": {"recall_fake": 0.8}}}


def test_empty_folder_gives_no_sections(tmp_path: Path) -> None:
    assert rs.build_results(tmp_path) == {}


def test_models_section_averages_transformer_seeds_and_ignores_debug_runs(tmp_path: Path) -> None:
    write(tmp_path / "classical_metrics.json", {n: classical_entry(0.9) for n in rs.MODEL_ROWS} | {"source_majority_oracle": {"test": metrics(0.81)}})
    for seed, f1 in ((42, 0.94), (43, 0.96)):
        run = classical_entry(f1) | {"model": "muril", "seed": seed}
        run["outside"]["xfact_hi"] = {"recall_fake": 0.9}
        write(tmp_path / "transformers" / f"muril_seed{seed}.json", run)
    write(tmp_path / "transformers" / "muril-debug_seed1.json", classical_entry(0.1) | {"model": "muril", "seed": 1})
    out = rs.build_results(tmp_path)
    muril = next(r for r in out["models"] if r["model"] == "muril")
    assert muril["seeds"] == 2 and muril["test_f1"] == pytest.approx(0.95) and muril["xfact_recall"] == 0.9
    assert [r["model"] for r in out["models"]] == ["majority", "style_only", "word_lr", "char_svm", "muril"] and out["source_oracle_f1"] == 0.81


def test_loso_section_pairs_seen_and_unseen_accuracy(tmp_path: Path) -> None:
    write(tmp_path / "transformers" / "muril_seed42.json", {"test_by_source": {"ifnd": {"accuracy": 0.96}}})
    write(tmp_path / "loso" / "muril_ifnd_seed42.json", {"held_out": "ifnd", "held_out_metrics": {"n": 6000, "fake_share": 0.0, "accuracy": 0.22}})
    write(tmp_path / "loso" / "char_svm_ifnd.json", {"held_out_metrics": {"accuracy": 0.16}})
    row = rs.build_results(tmp_path)["loso"][0]
    assert row == {"source": "ifnd", "rows": 6000, "fake_share": 0.0, "seen_accuracy": 0.96, "unseen_accuracy": 0.22, "unseen_auc": None, "classical_unseen_accuracy": 0.16}


def test_other_sections(tmp_path: Path) -> None:
    write(tmp_path / "calibration.json", {"systems": {"ensemble (mean of 6)": {"sets": {"liar2": {"raw": {"accuracy": 0.65, "mean_confidence": 0.9, "ece": 0.26, "wrong_and_90pc_sure": 0.21}}}}}})
    write(tmp_path / "crosslingual" / "muril_hi_seed42.json", {"model": "muril", "trained_on": "hi", "tests": {"hi": metrics(0.94), "en": metrics(0.77)}})
    write(tmp_path / "isot_leakage.json", {"rule_reuters": {"accuracy": 0.993}, "reuters_share": {"real": 0.998, "fake": 0.012},
                                           "variants": {"first 60 words": {"inside_isot": metrics(0.99), "our_test_split": metrics(0.35), "liar2": metrics(0.42)}}})
    write(tmp_path / "retrieval_judgements.json", [{"band": "en 0.60-0.70", "judgement": "same"}, {"band": "en 0.60-0.70", "judgement": "different"}, {"band": "en 0.70-0.85", "judgement": "same"}])
    write(tmp_path / "explanation_eval.json", {"rows": [{"method": "occlusion", "share_clear_driver": 0.385, "flip_rate_explained_clear": 0.758, "flip_rate_random_clear": 0.103}]})
    out = rs.build_results(tmp_path)
    assert out["calibration"][0]["ece"] == 0.26 and out["crosslingual"][0]["english_f1"] == 0.77
    assert out["isot"]["rule_accuracy"] == 0.993 and out["isot"]["our_test_f1"] == 0.35
    assert out["retrieval"] == {"at_0.6": {"same_claim": 2, "judged": 3}, "at_0.7": {"same_claim": 1, "judged": 1}}
    assert out["explanation"]["flip_explained"] == 0.758


@pytest.mark.skipif(not (project_path("reports") / "loso_results.md").exists(), reason="stage reports not present")
def test_the_real_reports_produce_every_section() -> None:
    out = rs.build_results()
    assert {"models", "source_oracle_f1", "loso", "calibration", "crosslingual", "isot", "retrieval", "explanation"} <= set(out)
    assert len(out["loso"]) == 5 and out["retrieval"]["at_0.7"]["judged"] >= 10
    muril = next(r for r in out["models"] if r["model"] == "muril")
    assert muril["seeds"] == 3 and 0.9 < muril["test_f1"] < 1.0 and muril["liar2_f1"] < 0.7
