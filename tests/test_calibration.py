"""Calibration maths checked by hand. CPU only."""

from __future__ import annotations

import numpy as np
import pytest

from fnd import calibration as cal


def test_ece_is_zero_when_confidence_matches_accuracy() -> None:
    y = np.array([1] * 9 + [0])                     # model says 90% fake for all: right 9 of 10 times
    assert cal.ece(y, np.full(10, 0.9)) == pytest.approx(0.0, abs=1e-9)


def test_ece_is_large_for_an_overconfident_model() -> None:
    y = np.array([1, 0] * 50)                       # 99% sure, right half of the time
    assert cal.ece(y, np.full(100, 0.99)) == pytest.approx(0.49, abs=1e-6)


def test_confidence_is_the_probability_of_the_chosen_answer() -> None:
    assert cal.confidence(np.array([0.9, 0.2, 0.5])).tolist() == [0.9, 0.8, 0.5]


def test_temperature_above_one_softens_below_one_sharpens() -> None:
    p = np.array([0.9])
    assert cal.apply_temperature(p, 2.0)[0] < 0.9 < cal.apply_temperature(p, 0.5)[0]
    assert cal.apply_temperature(p, 1.0)[0] == pytest.approx(0.9)


def test_temperature_fit_recovers_overconfidence() -> None:
    rng = np.random.default_rng(0)
    true_logit = rng.normal(0, 1.5, 20000)
    y = (rng.random(20000) < 1 / (1 + np.exp(-true_logit))).astype(int)
    p_overconfident = 1 / (1 + np.exp(-3 * true_logit))      # model exaggerates by a factor 3
    assert cal.fit_temperature(p_overconfident, y) == pytest.approx(3.0, rel=0.1)


def test_temperature_scaling_never_changes_which_answer_is_given() -> None:
    p = np.array([0.1, 0.4, 0.51, 0.7, 0.99])
    assert ((cal.apply_temperature(p, 2.5) >= 0.5) == (p >= 0.5)).all()


def test_choose_tau_reaches_target_on_validation() -> None:
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 5000)
    sure = rng.random(5000) < 0.5
    p = np.where(sure, np.where(y == 1, 0.97, 0.03), 0.55)       # the "sure" half is always right; the rest is a coin flip
    p = np.where(~sure & (rng.random(5000) < 0.5), 1 - p, p)
    tau = cal.choose_tau(y, p, 0.95)
    answered = cal.confidence(p) >= tau
    # the coin-flip half has confidence 0.55, so the smallest threshold that excludes it is just above 0.55
    assert 0.55 < tau <= 0.57
    assert ((p >= 0.5).astype(int) == y)[answered].mean() >= 0.95 and 0.4 < answered.mean() < 0.6


def test_choose_tau_gives_up_when_the_target_is_unreachable() -> None:
    y = np.array([1, 0] * 100)
    assert cal.choose_tau(y, np.full(200, 0.8)) == 1.0


def test_error_detection_auc_is_one_when_confidence_separates_perfectly_and_none_without_errors() -> None:
    y = np.array([1, 1, 0, 0])
    p = np.array([0.99, 0.2, 0.01, 0.55])                        # wrong ones: index 1 (conf 0.8) and 3 (0.55); right: 0.99, 0.99
    assert cal.error_detection_auc(y, p) == 1.0
    assert cal.error_detection_auc(np.array([1, 0]), np.array([0.9, 0.1])) is None


def test_summarise_reports_answered_share_and_accuracy() -> None:
    y = np.array([1, 1, 0, 0, 1, 0])
    p = np.array([0.95, 0.95, 0.05, 0.6, 0.55, 0.45])            # tau 0.9 answers the first three, all right
    s = cal.summarise(y, p, tau=0.9)
    assert s["answered_share"] == 0.5 and s["accuracy_when_answered"] == 1.0 and s["n"] == 6


def test_reliability_points_counts_add_up() -> None:
    y = np.array([1, 0, 1, 1])
    pts = cal.reliability_points(y, np.array([0.9, 0.6, 0.95, 0.52]))
    assert sum(c for _, _, c in pts) == 4


def test_sweep_trades_coverage_for_accuracy() -> None:
    y = np.array([1, 1, 0, 0])
    p = np.array([0.99, 0.6, 0.01, 0.55])                        # right, right, right, wrong(0.55 -> fake)
    rows = cal.sweep(y, p, (0.5, 0.9))
    assert rows[0] == {"tau": 0.5, "answered_share": 1.0, "accuracy_when_answered": 0.75}
    assert rows[1] == {"tau": 0.9, "answered_share": 0.5, "accuracy_when_answered": 1.0}
