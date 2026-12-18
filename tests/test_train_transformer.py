"""Stage 4 helpers on tiny inputs, plus one real (but very short) fine-tuning run."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from fnd import train_transformer as tt


def test_class_weights_give_the_rarer_class_more_weight() -> None:
    w = tt.class_weights([0] * 60 + [1] * 40)
    assert w[1] > w[0] and w[0].item() == pytest.approx(100 / 120) and w[1].item() == pytest.approx(100 / 80)


def test_learning_rate_rises_then_falls_to_zero() -> None:
    f = [tt.learning_rate_factor(s, 100, 0.1) for s in range(101)]
    assert f[0] == 0.0 and f[10] == pytest.approx(1.0) and f[100] == 0.0
    assert all(f[i] <= f[i + 1] for i in range(10)) and all(f[i] >= f[i + 1] for i in range(10, 100))


def test_make_batch_pads_and_masks() -> None:
    ids, mask = tt.make_batch([[5, 6, 7], [8]], pad_id=0, device=torch.device("cpu"))
    assert ids.tolist() == [[5, 6, 7], [8, 0, 0]] and mask.tolist() == [[1, 1, 1], [1, 0, 0]]


class _Fake(torch.nn.Module):
    """Pretends to be a model: P(fake) depends only on the first token id, so order mix-ups show up."""

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):  # noqa: D401
        fake_logit = input_ids[:, 0].float()
        logits = torch.stack([torch.zeros_like(fake_logit), fake_logit], dim=1)
        return type("Out", (), {"logits": logits})()


def test_predictions_come_back_in_the_original_order_whatever_the_lengths() -> None:
    ids = [[1, 9, 9, 9, 9], [3], [2, 9], [0, 9, 9]]
    p = tt.predict_fake_probability(_Fake(), ids, pad_id=0, device=torch.device("cpu"), batch_size=2)
    expected = 1 / (1 + np.exp(-np.array([1.0, 3.0, 2.0, 0.0])))
    assert np.allclose(p, expected, atol=1e-6)


def test_mean_std_format() -> None:
    assert tt.mean_std([0.9, 0.92]) == "0.910 ± 0.010"


@pytest.mark.models
def test_a_real_short_run_trains_saves_and_reports(tmp_path, monkeypatch) -> None:
    """XLM-R on 64 made-up texts for 1 epoch: checks the whole path works with the real weights."""
    monkeypatch.setattr(tt, "project_path", lambda name: tmp_path)
    rows = [{"id": f"x{i}", "text": ("miracle cure viral video " if i % 2 else "council approved the budget ") + str(i),
             "label": i % 2, "language": "en", "source": "s", "origin": "o", "split": "x"} for i in range(64)]
    frame = pd.DataFrame(rows)
    data = {"train": frame, "val": frame.head(20), "test": frame.head(20), "liar2": frame.head(20), "xfact_hi": frame[frame.label == 1].head(10), "isot": frame.head(20)}
    r = tt.run_one("xlmr", seed=1, data=data, epochs=1, save_weights=False)
    assert 0.0 <= r["test"]["macro_f1"] <= 1.0 and r["history"][0]["kept"]
    assert list(tmp_path.rglob("test_predictions.csv")) and list(tmp_path.rglob("*_seed1.json"))
