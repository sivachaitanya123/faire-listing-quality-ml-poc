"""Feature engineering for product listing quality analysis.

Extracts structured features from raw listing data including text
statistics, attribute completeness ratios, and readability scores.
"""

from __future__ import annotations

import re
import math
from typing import Any

from config import MIN_TITLE_LENGTH, MIN_DESCRIPTION_LENGTH, REQUIRED_ATTRIBUTES


def compute_text_stats(text: str) -> dict[str, float]:
    """Compute basic text statistics for a listing field."""
    if not text:
        return {
            "char_count": 0,
            "word_count": 0,
            "avg_word_length": 0.0,
            "sentence_count": 0,
            "uppercase_ratio": 0.0,
        }
    words = text.split()
    sentences = [s for s in re.split(r"[.!?]+", text) if s.strip()]
    alpha_chars = [c for c in text if c.isalpha()]
    upper_count = sum(1 for c in alpha_chars if c.isupper())
    return {
        "char_count": len(text),
        "word_count": len(words),
        "avg_word_length": sum(len(w) for w in words) / max(len(words), 1),
        "sentence_count": len(sentences),
        "uppercase_ratio": upper_count / max(len(alpha_chars), 1),
    }


def compute_attribute_completeness(listing: dict[str, Any]) -> float:
    """Return the fraction of required attributes that are present and non-empty."""
    present = sum(
        1 for attr in REQUIRED_ATTRIBUTES if listing.get(attr) not in (None, "", [])
    )
    return present / max(len(REQUIRED_ATTRIBUTES), 1)


def compute_keyword_density(text: str, keywords: list[str] | None = None) -> float:
    """Compute keyword density as fraction of words that are marketplace keywords."""
    if not text or not keywords:
        return 0.0
    text_lower = text.lower()
    words = text_lower.split()
    if not words:
        return 0.0
    hits = sum(1 for kw in keywords if kw.lower() in text_lower)
    return hits / len(keywords)


def extract_features(listing: dict[str, Any], keywords: list[str] | None = None) -> dict[str, Any]:
    """Extract all features from a single listing.

    Parameters
    ----------
    listing : dict
        Raw listing data with keys like title, description, category, price, etc.
    keywords : list[str] | None
        Optional list of marketplace keywords for density calculation.

    Returns
    -------
    dict with feature values.
    """
    title = listing.get("title", "")
    description = listing.get("description", "")

    title_stats = compute_text_stats(title)
    desc_stats = compute_text_stats(description)
    attr_completeness = compute_attribute_completeness(listing)
    kw_density = compute_keyword_density(
        f"{title} {description}", keywords
    )

    # Boolean quality signals
    title_adequate = title_stats["word_count"] >= 3 and title_stats["char_count"] >= MIN_TITLE_LENGTH
    desc_adequate = desc_stats["word_count"] >= 10 and desc_stats["char_count"] >= MIN_DESCRIPTION_LENGTH
    has_price = listing.get("price") is not None
    has_images = bool(listing.get("images"))

    return {
        "title_char_count": title_stats["char_count"],
        "title_word_count": title_stats["word_count"],
        "title_avg_word_length": title_stats["avg_word_length"],
        "title_uppercase_ratio": title_stats["uppercase_ratio"],
        "desc_char_count": desc_stats["char_count"],
        "desc_word_count": desc_stats["word_count"],
        "desc_sentence_count": desc_stats["sentence_count"],
        "desc_avg_word_length": desc_stats["avg_word_length"],
        "attribute_completeness": attr_completeness,
        "keyword_density": kw_density,
        "title_adequate": title_adequate,
        "desc_adequate": desc_adequate,
        "has_price": has_price,
        "has_images": has_images,
        "image_count": len(listing.get("images", [])),
    }
