"""End-to-end tests for preprocessing, training, and emotion prediction."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.predict import BASELINE_VALIDATION_CASES, predict_emotion
from src.preprocess import preprocess_text
from src.train import DEFAULT_DATA_PATH, train_and_select_best_model


def test_preprocess_text_preserves_negations_and_cleans_noise() -> None:
    raw = "I'm NOT happy about https://example.com/error 12345!!!"
    cleaned = preprocess_text(raw)
    tokens = cleaned.split()

    assert "not" in tokens
    assert "happi" in tokens
    assert "https" not in tokens
    assert "12345" not in tokens


def test_preprocess_text_expands_contractions() -> None:
    cleaned = preprocess_text("I don't feel scared anymore.")
    tokens = cleaned.split()
    assert "not" in tokens


def test_preprocess_text_type_validation() -> None:
    with pytest.raises(TypeError):
        preprocess_text(123)  # type: ignore[arg-type]


def test_train_and_predict_baseline_cases(tmp_path: Path) -> None:
    model_dir = tmp_path / "models"
    metadata = train_and_select_best_model(
        data_path=DEFAULT_DATA_PATH,
        model_dir=model_dir,
        test_size=0.2,
        random_state=42,
    )

    assert (model_dir / "emotion_model.joblib").exists()
    assert (model_dir / "tfidf_vectorizer.joblib").exists()
    assert (model_dir / "model_metadata.json").exists()
    assert metadata["num_samples"] == 250

    for text, expected_emotion in BASELINE_VALIDATION_CASES:
        result = predict_emotion(text, model_dir=model_dir)
        assert result["emotion"] == expected_emotion


def test_predict_emotion_error_handling(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        predict_emotion("   ", model_dir=tmp_path)

    with pytest.raises(ValueError):
        predict_emotion("!!! 12345", model_dir=tmp_path)

    with pytest.raises(FileNotFoundError):
        predict_emotion("I am happy today", model_dir=tmp_path / "missing_dir")
