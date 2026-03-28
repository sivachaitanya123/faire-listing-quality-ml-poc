"""Multi-dimensional quality scoring engine for product listings.

Evaluates listings across six quality dimensions and produces
a composite quality score with per-dimension breakdowns.
"""

from __future__ import annotations

from typing import Any

from config import SCORING_WEIGHTS, QUALITY_THRESHOLDS, REQUIRED_ATTRIBUTES


class QualityScorer:
    """Scores product listings on multiple quality dimensions.

    Dimensions
    ----------
    - title_quality: Title length, clarity, keyword presence
    - description_quality: Description depth, sentence structure
    - attribute_completeness: Fraction of required attributes filled
    - keyword_density: Marketplace keyword coverage
    - image_signals: Image count and metadata presence
    - category_match: Category assignment quality
    """

    def __init__(self, weights: dict[str, float] | None = None) -> None:
        self.weights = weights or SCORING_WEIGHTS

    def score(self, listing: dict[str, Any], features: dict[str, Any]) -> dict[str, Any]:
        """Compute composite quality score for a listing.

        Parameters
        ----------
        listing : dict
            Raw listing data.
        features : dict
            Pre-computed features from feature_engineering.extract_features().

        Returns
        -------
        dict with composite_score, label, and per-dimension scores.
        """
        dim_scores = {
            "title_quality": self._score_title(features),
            "description_quality": self._score_description(features),
            "attribute_completeness": features.get("attribute_completeness", 0.0),
            "keyword_density": min(features.get("keyword_density", 0.0) * 2, 1.0),
            "image_signals": self._score_images(features),
            "category_match": self._score_category(listing),
        }

        composite = sum(
            dim_scores[dim] * self.weights.get(dim, 0.0)
            for dim in dim_scores
        )
        composite = round(min(max(composite, 0.0), 1.0), 4)

        if composite >= QUALITY_THRESHOLDS["high"]:
            label = "high"
        elif composite >= QUALITY_THRESHOLDS["low"]:
            label = "medium"
        else:
            label = "low"

        return {
            "composite_score": composite,
            "label": label,
            "dimensions": {k: round(v, 4) for k, v in dim_scores.items()},
        }

    def recommend_improvements(self, score_result: dict[str, Any]) -> list[str]:
        """Generate actionable improvement recommendations based on scores."""
        recs: list[str] = []
        dims = score_result.get("dimensions", {})

        if dims.get("title_quality", 1.0) < 0.6:
            recs.append(
                "Improve title: add descriptive keywords, ensure 5+ words, "
                "avoid ALL CAPS or generic phrases."
            )
        if dims.get("description_quality", 1.0) < 0.6:
            recs.append(
                "Enhance description: add 50+ words with product details, "
                "materials, use cases, and dimensions."
            )
        if dims.get("attribute_completeness", 1.0) < 0.6:
            recs.append(
                "Fill missing attributes: ensure brand, material, dimensions, "
                "and category are populated."
            )
        if dims.get("keyword_density", 1.0) < 0.3:
            recs.append(
                "Add marketplace keywords: include relevant product type, "
                "style, and use-case terms in title and description."
            )
        if dims.get("image_signals", 1.0) < 0.5:
            recs.append(
                "Add more product images: aim for 3+ high-quality images "
                "showing different angles and context."
            )
        if dims.get("category_match", 1.0) < 0.5:
            recs.append(
                "Review category assignment: ensure the product is in the "
                "most specific applicable category."
            )

        if not recs:
            recs.append("Listing quality is strong across all dimensions.")

        return recs

    # ------------------------------------------------------------------
    # Dimension scorers
    # ------------------------------------------------------------------

    @staticmethod
    def _score_title(features: dict[str, Any]) -> float:
        """Score title quality on [0, 1]."""
        wc = features.get("title_word_count", 0)
        upper_ratio = features.get("title_uppercase_ratio", 0.0)

        # Word count component (3-12 words ideal)
        if wc < 3:
            len_score = wc / 3.0
        elif wc <= 12:
            len_score = 1.0
        else:
            len_score = max(1.0 - (wc - 12) * 0.05, 0.5)

        # Penalize ALL CAPS
        caps_penalty = 0.3 if upper_ratio > 0.5 else 0.0

        return max(len_score - caps_penalty, 0.0)

    @staticmethod
    def _score_description(features: dict[str, Any]) -> float:
        """Score description quality on [0, 1]."""
        wc = features.get("desc_word_count", 0)
        sc = features.get("desc_sentence_count", 0)

        # Length component
        len_score = min(wc / 80.0, 1.0) * 0.6

        # Structure component (multiple sentences preferred)
        struct_score = min(sc / 4.0, 1.0) * 0.4

        return len_score + struct_score

    @staticmethod
    def _score_images(features: dict[str, Any]) -> float:
        """Score image signals on [0, 1]."""
        count = features.get("image_count", 0)
        if count == 0:
            return 0.0
        return min(count / 5.0, 1.0)

    @staticmethod
    def _score_category(listing: dict[str, Any]) -> float:
        """Score category assignment quality on [0, 1]."""
        category = listing.get("category", "")
        if not category:
            return 0.0
        # Deeper category paths indicate better specificity
        depth = category.count(">") + category.count("/") + 1
        return min(depth / 3.0, 1.0)
