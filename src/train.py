"""End-to-end training, evaluation, and model selection pipeline for Emotion Detection."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

# Ensure direct script execution (`python src/train.py`) resolves `src.*` imports cleanly.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocess import preprocess_text  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

EXPECTED_EMOTIONS = ("Happiness", "Sadness", "Anger", "Fear", "Surprise")
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "emotions_dataset.csv"
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models"


def load_dataset(data_path: Path) -> pd.DataFrame:
    """Load and validate the emotion dataset CSV.

    Args:
        data_path: Path to the CSV file containing ``text`` and ``emotion`` columns.

    Returns:
        Cleaned DataFrame with non-empty ``text`` and ``emotion`` strings.

    Raises:
        FileNotFoundError: If ``data_path`` does not exist.
        ValueError: If required columns are missing or dataset is empty/invalid.
    """
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {data_path}")

    df = pd.read_csv(data_path)
    required_columns = {"text", "emotion"}
    missing_cols = required_columns - set(df.columns)
    if missing_cols:
        raise ValueError(f"Dataset missing required columns: {sorted(missing_cols)}")

    df = df.dropna(subset=["text", "emotion"]).copy()
    df["text"] = df["text"].astype(str).str.strip()
    df["emotion"] = df["emotion"].astype(str).str.strip()
    df = df[(df["text"] != "") & (df["emotion"] != "")].reset_index(drop=True)

    if df.empty:
        raise ValueError("Dataset contains no valid non-empty rows.")

    unknown_labels = set(df["emotion"].unique()) - set(EXPECTED_EMOTIONS)
    if unknown_labels:
        logger.warning("Found unexpected emotion labels: %s", sorted(unknown_labels))

    return df


def build_candidate_models(random_state: int) -> Dict[str, Any]:
    """Instantiate the candidate scikit-learn classifiers for comparison."""
    return {
        "LogisticRegression": LogisticRegression(
            max_iter=1000,
            C=2.0,
            random_state=random_state,
        ),
        "MultinomialNB": MultinomialNB(alpha=0.5),
        "LinearSVC": LinearSVC(
            C=1.0,
            random_state=random_state,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=200,
            random_state=random_state,
            n_jobs=-1,
        ),
    }


def evaluate_model(
    name: str,
    model: Any,
    X_test_vec: Any,
    y_test: pd.Series,
    labels: Tuple[str, ...],
) -> Dict[str, Any]:
    """Compute evaluation metrics and print classification report and confusion matrix."""
    y_pred = model.predict(X_test_vec)
    accuracy = float(accuracy_score(y_test, y_pred))
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        y_test, y_pred, average="macro", zero_division=0
    )
    precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_test, y_pred, average="weighted", zero_division=0
    )

    report = classification_report(
        y_test,
        y_pred,
        labels=list(labels),
        zero_division=0,
    )
    cm = confusion_matrix(y_test, y_pred, labels=list(labels))

    print("=" * 72)
    print(f"Model: {name}")
    print(f"Accuracy: {accuracy:.4f} | Macro F1: {f1_macro:.4f} | Weighted F1: {f1_weighted:.4f}")
    print("\nClassification Report:")
    print(report)
    print("Confusion Matrix (rows=actual, cols=predicted):")
    cm_df = pd.DataFrame(cm, index=list(labels), columns=list(labels))
    print(cm_df)

    return {
        "name": name,
        "accuracy": accuracy,
        "precision_macro": float(precision_macro),
        "recall_macro": float(recall_macro),
        "f1_macro": float(f1_macro),
        "precision_weighted": float(precision_weighted),
        "recall_weighted": float(recall_weighted),
        "f1_weighted": float(f1_weighted),
        "supports_proba": bool(hasattr(model, "predict_proba")),
        "confusion_matrix": cm.tolist(),
    }


def train_and_select_best_model(
    data_path: Path = DEFAULT_DATA_PATH,
    model_dir: Path = DEFAULT_MODEL_DIR,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Run the full training, evaluation, comparison, and artifact persistence pipeline."""
    logger.info("Loading dataset from %s", data_path)
    df = load_dataset(data_path)

    logger.info("Dataset loaded: %d rows across %d classes.", len(df), df["emotion"].nunique())
    class_counts = df["emotion"].value_counts().to_dict()
    logger.info("Class distribution: %s", class_counts)

    df["processed_text"] = df["text"].apply(preprocess_text)
    empty_after_clean = (df["processed_text"].str.strip() == "").sum()
    if empty_after_clean > 0:
        logger.warning("%d rows became empty after preprocessing and will be dropped.", empty_after_clean)
        df = df[df["processed_text"].str.strip() != ""].reset_index(drop=True)

    X = df["processed_text"]
    y = df["emotion"]

    # Stratified split prevents class imbalance between train and test folds.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    logger.info("Split complete: %d train samples, %d test samples.", len(X_train), len(X_test))

    # Fit TF-IDF strictly on training data to avoid data leakage.
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=5000)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    logger.info("TF-IDF vocabulary size: %d features.", len(vectorizer.vocabulary_))

    labels = tuple(label for label in EXPECTED_EMOTIONS if label in set(y.unique()))
    if not labels:
        labels = tuple(sorted(y.unique()))

    candidates = build_candidate_models(random_state=random_state)
    results = []
    trained_models: Dict[str, Any] = {}

    for name, model in candidates.items():
        logger.info("Training %s...", name)
        model.fit(X_train_vec, y_train)
        trained_models[name] = model
        metrics = evaluate_model(name, model, X_test_vec, y_test, labels=labels)
        results.append(metrics)

    # Rank by Macro F1, then Accuracy, then whether predict_proba is natively supported.
    results_sorted = sorted(
        results,
        key=lambda item: (item["f1_macro"], item["accuracy"], int(item["supports_proba"])),
        reverse=True,
    )
    best_result = results_sorted[0]
    best_model_name = best_result["name"]
    best_model = trained_models[best_model_name]

    print("=" * 72)
    print("Model Comparison Summary:")
    summary_df = pd.DataFrame(
        [
            {
                "Model": r["name"],
                "Accuracy": round(r["accuracy"], 4),
                "Macro Precision": round(r["precision_macro"], 4),
                "Macro Recall": round(r["recall_macro"], 4),
                "Macro F1": round(r["f1_macro"], 4),
                "Supports Proba": r["supports_proba"],
            }
            for r in results_sorted
        ]
    )
    print(summary_df.to_string(index=False))
    print(f"\nSelected Best Model: {best_model_name} (Macro F1={best_result['f1_macro']:.4f}, Accuracy={best_result['accuracy']:.4f})")

    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "emotion_model.joblib"
    vectorizer_path = model_dir / "tfidf_vectorizer.joblib"
    metadata_path = model_dir / "model_metadata.json"

    joblib.dump(best_model, model_path)
    joblib.dump(vectorizer, vectorizer_path)

    metadata = {
        "best_model": best_model_name,
        "labels": list(labels),
        "dataset_path": str(data_path),
        "num_samples": int(len(df)),
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "tfidf_params": {"ngram_range": [1, 2], "max_features": 5000},
        "vocabulary_size": int(len(vectorizer.vocabulary_)),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "evaluation_results": results_sorted,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    logger.info("Saved best model to %s", model_path)
    logger.info("Saved TF-IDF vectorizer to %s", vectorizer_path)
    logger.info("Saved training metadata to %s", metadata_path)

    return metadata


def parse_args() -> argparse.Namespace:
    """Parse command-line options for training."""
    parser = argparse.ArgumentParser(description="Train and compare Emotion Detection classifiers.")
    parser.add_argument(
        "--data-path",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help="Path to the CSV dataset (default: data/emotions_dataset.csv).",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=DEFAULT_MODEL_DIR,
        help="Directory where trained model artifacts are saved (default: models/).",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Fraction of dataset reserved for stratified testing (default: 0.2).",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    try:
        train_and_select_best_model(
            data_path=args.data_path,
            model_dir=args.model_dir,
            test_size=args.test_size,
            random_state=args.random_state,
        )
    except Exception as exc:
        logger.error("Training failed: %s", exc)
        sys.exit(1)
