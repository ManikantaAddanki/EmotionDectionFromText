"""NLP text preprocessing utilities for Emotion Detection from Text."""

from __future__ import annotations

import logging
import re
from functools import lru_cache
from typing import Set

import nltk
from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer
from nltk.tokenize import word_tokenize

logger = logging.getLogger(__name__)

# Negation words that must be retained so sentiment/emotion polarity is not inverted.
NEGATION_WORDS: Set[str] = {
    "no",
    "not",
    "nor",
    "never",
    "neither",
    "none",
    "nothing",
    "nowhere",
    "hardly",
    "scarcely",
    "barely",
    "cannot",
    "without",
}

# Fallback stopword set used only if NLTK stopwords cannot be loaded/downloaded.
_FALLBACK_STOPWORDS: Set[str] = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "did",
    "do", "does", "doing", "for", "from", "had", "has", "have", "having", "he",
    "her", "here", "hers", "herself", "him", "himself", "his", "how", "i", "if",
    "in", "into", "is", "it", "its", "itself", "me", "my", "myself", "of", "on",
    "or", "our", "ours", "ourselves", "she", "so", "some", "such", "than", "that",
    "the", "their", "theirs", "them", "themselves", "then", "there", "these",
    "they", "this", "those", "to", "too", "very", "was", "we", "were", "what",
    "when", "where", "which", "who", "whom", "why", "will", "with", "you", "your",
    "yours", "yourself", "yourselves", "am",
}

_URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_CONTRACTION_NOT_PATTERN = re.compile(r"\b(\w+)n't\b", re.IGNORECASE)
_NON_ALPHA_PATTERN = re.compile(r"[^a-z\s]")
_MULTISPACE_PATTERN = re.compile(r"\s+")


def _ensure_nltk_resource(resource_path: str, package_name: str) -> bool:
    """Check whether an NLTK resource exists, downloading it quietly if missing."""
    try:
        nltk.data.find(resource_path)
        return True
    except LookupError:
        try:
            nltk.download(package_name, quiet=True)
            nltk.data.find(resource_path)
            return True
        except Exception as exc:  # pragma: no cover - defensive offline fallback
            logger.debug("NLTK resource '%s' unavailable (%s); using fallback.", package_name, exc)
            return False


@lru_cache(maxsize=1)
def _get_nlp_resources() -> tuple[Set[str], SnowballStemmer, bool]:
    """Initialize and cache stopwords, Snowball stemmer, and tokenizer availability."""
    has_stopwords = _ensure_nltk_resource("corpora/stopwords", "stopwords")
    has_punkt = _ensure_nltk_resource("tokenizers/punkt_tab", "punkt_tab")
    if not has_punkt:
        has_punkt = _ensure_nltk_resource("tokenizers/punkt", "punkt")

    if has_stopwords:
        stop_words = set(stopwords.words("english")) - NEGATION_WORDS
    else:
        stop_words = _FALLBACK_STOPWORDS - NEGATION_WORDS

    stemmer = SnowballStemmer("english")
    return stop_words, stemmer, has_punkt


def preprocess_text(text: str) -> str:
    """Clean and normalize raw input text for emotion classification.

    Steps performed:
    1. Validate and lowercase the input text.
    2. Remove URLs via regular expressions.
    3. Expand negated contractions (e.g., ``can't`` -> ``can not``, ``don't`` -> ``do not``).
    4. Remove numbers, punctuation, and special characters via regular expressions.
    5. Tokenize text and filter out stopwords while preserving negation words.
    6. Apply English Snowball stemming to normalize word variants.

    Args:
        text: Raw input string to preprocess.

    Returns:
        A whitespace-joined string of normalized tokens.

    Raises:
        TypeError: If ``text`` is not a string.
    """
    if not isinstance(text, str):
        raise TypeError(f"Expected text to be str, got {type(text).__name__}.")

    cleaned = text.strip().lower()
    if not cleaned:
        return ""

    # Remove URLs first so domain fragments do not leak into tokens.
    cleaned = _URL_PATTERN.sub(" ", cleaned)

    # Preserve negation intent inside contractions before punctuation removal.
    cleaned = cleaned.replace("won't", "will not").replace("can't", "can not")
    cleaned = _CONTRACTION_NOT_PATTERN.sub(r"\1 not", cleaned)

    # Remove punctuation, numbers, and special characters, keeping ASCII letters & spaces.
    cleaned = _NON_ALPHA_PATTERN.sub(" ", cleaned)
    cleaned = _MULTISPACE_PATTERN.sub(" ", cleaned).strip()

    if not cleaned:
        return ""

    stop_words, stemmer, has_punkt = _get_nlp_resources()
    tokens = word_tokenize(cleaned) if has_punkt else cleaned.split()

    processed_tokens = []
    for token in tokens:
        if token in stop_words:
            continue
        if len(token) <= 1 and token not in NEGATION_WORDS:
            continue
        processed_tokens.append(stemmer.stem(token))

    return " ".join(processed_tokens)
