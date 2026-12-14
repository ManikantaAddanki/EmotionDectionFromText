"""Inference module and CLI for predicting emotions from raw text."""

from __future__ import annotations

import argparse
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocess import preprocess_text  # noqa: E402

DEFAULT_MODEL_DIR = PROJECT_ROOT / "models"
MODEL_FILENAME = "emotion_model.joblib"
VECTORIZER_FILENAME = "tfidf_vectorizer.joblib"

BASELINE_VALIDATION_CASES: List[Tuple[str, str]] = [
    ("I am very happy today!", "Happiness"),
    ("I feel very sad.", "Sadness"),
    ("I am extremely angry.", "Anger"),
    ("I am scared of the result.", "Fear"),
    ("Wow! This is amazing!", "Surprise"),
]


@lru_cache(maxsize=4)
def load_artifacts(model_dir: Path = DEFAULT_MODEL_DIR) -> Tuple[Any, Any]:
    """Load and cache the trained classifier and fitted TF-IDF vectorizer.

    Args:
        model_dir: Directory containing ``emotion_model.joblib`` and ``tfidf_vectorizer.joblib``.

    Returns:
        Tuple of ``(model, vectorizer)``.

    Raises:
        FileNotFoundError: If either artifact is missing from ``model_dir``.
    """
    resolved_dir = Path(model_dir).resolve()
    model_path = resolved_dir / MODEL_FILENAME
    vectorizer_path = resolved_dir / VECTORIZER_FILENAME

    if not model_path.exists() or not vectorizer_path.exists():
        raise FileNotFoundError(
            f"Trained artifacts not found in '{resolved_dir}'. "
            "Run `python src/train.py` first to train and save the model."
        )

    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)
    return model, vectorizer


def predict_emotion(
    text: str,
    model_dir: Path = DEFAULT_MODEL_DIR,
) -> Dict[str, Any]:
    """Predict the dominant emotion and optional class probabilities for a text string.

    Args:
        text: Raw user input text.
        model_dir: Directory containing the saved model and TF-IDF vectorizer.

    Returns:
        Dictionary with keys:
        - ``text``: Original input text.
        - ``processed_text``: Preprocessed token string.
        - ``emotion``: Predicted emotion label.
        - ``confidence``: Top class probability (float) if supported, else ``None``.
        - ``probabilities``: Mapping of emotion -> probability sorted descending if supported, else ``None``.

    Raises:
        TypeError: If ``text`` is not a string.
        ValueError: If ``text`` is empty or contains no meaningful tokens after preprocessing.
        FileNotFoundError: If model artifacts have not been trained/saved yet.
    """
    if not isinstance(text, str):
        raise TypeError(f"Expected text to be str, got {type(text).__name__}.")

    if not text.strip():
        raise ValueError("Input text cannot be empty or whitespace.")

    processed = preprocess_text(text)
    if not processed:
        raise ValueError(
            "Input text contains no recognizable words after preprocessing."
        )

    model, vectorizer = load_artifacts(Path(model_dir).resolve())
    features = vectorizer.transform([processed])
    predicted_label = str(model.predict(features)[0])

    probabilities: Optional[Dict[str, float]] = None
    confidence: Optional[float] = None

    if hasattr(model, "predict_proba"):
        raw_probs = model.predict_proba(features)[0]
        class_names = [str(cls) for cls in model.classes_]
        prob_pairs = sorted(
            zip(class_names, (float(p) for p in raw_probs)),
            key=lambda item: item[1],
            reverse=True,
        )
        probabilities = {label: round(prob, 4) for label, prob in prob_pairs}
        confidence = probabilities[predicted_label]

    return {
        "text": text,
        "processed_text": processed,
        "emotion": predicted_label,
        "confidence": confidence,
        "probabilities": probabilities,
    }


def format_prediction(result: Dict[str, Any]) -> str:
    """Format a prediction result dictionary for terminal display."""
    lines = [
        f"Input         : {result['text']}",
        f"Preprocessed  : {result['processed_text']}",
        f"Emotion       : {result['emotion']}",
    ]
    if result["probabilities"] is not None:
        probs_str = ", ".join(
            f"{label}: {prob:.2%}" for label, prob in result["probabilities"].items()
        )
        lines.append(f"Confidence    : {result['confidence']:.2%}")
        lines.append(f"Probabilities : {probs_str}")
    else:
        lines.append("Confidence    : N/A (selected model does not expose predict_proba)")
    return "\n".join(lines)


def verify_baseline_cases(model_dir: Path = DEFAULT_MODEL_DIR) -> bool:
    """Verify predictions on the 5 baseline validation sentences."""
    print("Running baseline emotion validation checks:")
    print("-" * 72)
    all_passed = True

    for text, expected_emotion in BASELINE_VALIDATION_CASES:
        result = predict_emotion(text, model_dir=model_dir)
        passed = result["emotion"] == expected_emotion
        all_passed = all_passed and passed
        status = "PASS" if passed else "FAIL"
        conf_str = (
            f"{result['confidence']:.2%}" if result["confidence"] is not None else "N/A"
        )
        print(
            f"[{status}] \"{text}\" -> Predicted: {result['emotion']} "
            f"(Expected: {expected_emotion}, Confidence: {conf_str})"
        )

    print("-" * 72)
    print(f"Baseline Validation Result: {'ALL 5 PASSED' if all_passed else 'SOME CASES FAILED'}")
    return all_passed


def run_interactive_cli(model_dir: Path = DEFAULT_MODEL_DIR) -> None:
    """Run an interactive terminal loop for live emotion prediction."""
    # Eagerly validate artifacts before entering prompt loop.
    load_artifacts(Path(model_dir).resolve())

    print("\nEmotion Detection Interactive CLI")
    print("Enter a sentence to classify (type 'quit' or 'exit' to stop).\n")

    while True:
        try:
            user_input = input("Text > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if user_input.lower() in {"quit", "exit", "q"}:
            print("Goodbye!")
            break

        if not user_input:
            print("Please enter non-empty text.\n")
            continue

        try:
            result = predict_emotion(user_input, model_dir=model_dir)
            print(format_prediction(result))
            print()
        except ValueError as exc:
            print(f"Input error: {exc}\n")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for inference."""
    parser = argparse.ArgumentParser(description="Predict emotion from text using saved ML artifacts.")
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=DEFAULT_MODEL_DIR,
        help="Directory containing trained model artifacts (default: models/).",
    )
    parser.add_argument(
        "--text",
        type=str,
        default=None,
        help="Predict emotion for a single text string and exit.",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Run verification on the 5 baseline validation inputs.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    try:
        if args.verify:
            success = verify_baseline_cases(model_dir=args.model_dir)
            sys.exit(0 if success else 1)
        elif args.text is not None:
            prediction = predict_emotion(args.text, model_dir=args.model_dir)
            print(format_prediction(prediction))
        else:
            verify_baseline_cases(model_dir=args.model_dir)
            run_interactive_cli(model_dir=args.model_dir)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
