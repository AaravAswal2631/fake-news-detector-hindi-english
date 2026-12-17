"""Stage 0 tests: settings, repeatability, Hindi handling and the website library."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from fastapi import FastAPI
from fastapi.testclient import TestClient
from indicnlp.normalize.indic_normalize import IndicNormalizerFactory
from lime.lime_text import LimeTextExplainer
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import AutoTokenizer

from fnd.check_env import check_versions
from fnd.config import PROJECT_ROOT, load_config, set_seed


def test_installed_versions_match_requirements() -> None:
    assert len(check_versions()) > 10


def test_config_has_expected_settings() -> None:
    cfg = load_config()
    assert cfg["labels"] == {"real": 0, "fake": 1}
    assert (PROJECT_ROOT / "requirements.txt").exists()


def test_seed_makes_random_numbers_repeatable() -> None:
    set_seed(7)
    first = (np.random.rand(3).tolist(), torch.rand(3).tolist())
    set_seed(7)
    assert first == (np.random.rand(3).tolist(), torch.rand(3).tolist())


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
def test_gpu_gives_same_answer_as_cpu() -> None:
    set_seed()
    a = torch.rand(64, 64)
    assert torch.allclose(a @ a, (a.cuda() @ a.cuda()).cpu(), atol=1e-3)


def test_default_tokenizer_breaks_hindi_and_ours_does_not() -> None:
    """Shows why the project needs its own Hindi word pattern."""
    text = ["वायरल वीडियो फर्जी है"]
    broken = TfidfVectorizer().fit(text).vocabulary_
    assert "वीडियो" not in broken
    fixed = TfidfVectorizer(token_pattern=r"[\wऀ-ॣ०-ॿ]+").fit(text).vocabulary_
    assert set(fixed) == {"वायरल", "वीडियो", "फर्जी", "है"}


def test_hindi_normaliser_merges_two_spellings_of_one_letter() -> None:
    normaliser = IndicNormalizerFactory().get_normalizer("hi")
    single, combined = "ज़", "ज़"  # both are the letter za
    assert single != combined
    assert normaliser.normalize(single) == normaliser.normalize(combined)


def test_lime_runs_on_hindi_with_our_word_splitter() -> None:
    def predict(texts: list[str]) -> np.ndarray:
        fake = np.array([0.9 if "फर्जी" in t else 0.1 for t in texts])
        return np.column_stack([1 - fake, fake])

    explainer = LimeTextExplainer(class_names=["real", "fake"], split_expression=r"\s+", random_state=42)
    words = explainer.explain_instance("यह वीडियो फर्जी है", predict, num_samples=200).as_list()
    assert words[0][0] == "फर्जी" and words[0][1] > 0


def test_fastapi_returns_hindi_correctly() -> None:
    app = FastAPI()

    @app.get("/ping")
    def ping() -> dict[str, str]:
        return {"message": "नमस्ते"}

    response = TestClient(app).get("/ping")
    assert response.status_code == 200
    assert response.json() == {"message": "नमस्ते"}


@pytest.mark.models
@pytest.mark.parametrize("key", ["muril", "xlmr"])
def test_tokenizer_round_trips_hindi(key: str) -> None:
    spec = load_config()["transformers"][key]
    tokenizer = AutoTokenizer.from_pretrained(spec["name"], revision=spec["revision"])
    text = "दिल्ली में आज बारिश हुई"
    assert tokenizer.decode(tokenizer(text)["input_ids"], skip_special_tokens=True).strip() == text
