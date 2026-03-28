"""NLP text classifier for product listing quality.

Uses TF-IDF vectorization with gradient boosting for quality
classification (high / medium / low). Designed for easy upgrade
to transformer-based models.
"""

from __future__ import annotations

from typing import Any

# Lazy imports for sklearn and numpy (heavy dependencies)
GradientBoostingClassifier = None
TfidfVectorizer = None
SklearnPipeline = None


def _ensure_sklearn():
    global GradientBoostingClassifier, TfidfVectorizer, SklearnPipeline
    if GradientBoostingClassifier is None:
        from sklearn.ensemble import GradientBoostingClassifier as _GBC
        from sklearn.feature_extraction.text import TfidfVectorizer as _TV
        from sklearn.pipeline import Pipeline as _P
        GradientBoostingClassifier = _GBC
        TfidfVectorizer = _TV
        SklearnPipeline = _P

from config import QUALITY_THRESHOLDS


class ListingTextClassifier:
    """Classifies product listing quality based on text content.

    The classifier operates in two modes:
    1. **Rule-based** (default): Uses heuristic scoring based on text
       features when no training data is available.
    2. **ML-based**: When trained with labeled data, uses TF-IDF +
       GradientBoosting for classification.
    """

    LABELS = ["low", "medium", "high"]

    def __init__(self) -> None:
        self._pipeline: Pipeline | None = None
        self._is_trained = False

    @property
    def is_trained(self) -> bool:
        return self._is_trained

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train(self, texts: list[str], labels: list[str]) -> dict[str, Any]:
        """Train the classifier on labeled listing texts.

        Parameters
        ----------
        texts : list[str]
            Combined title + description text for each listing.
        labels : list[str]
            Quality labels — one of "high", "medium", "low".

        Returns
        -------
        dict with training metadata.
        """
        _ensure_sklearn()
        self._pipeline = SklearnPipeline([
            ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1, 2))),
            ("clf", GradientBoostingClassifier(
                n_estimators=100,
                max_depth=4,
                learning_rate=0.1,
                random_state=42,
            )),
        ])
        self._pipeline.fit(texts, labels)
        self._is_trained = True
        return {"n_samples": len(texts), "model": "tfidf_gradient_boosting"}

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def predict(self, text: str) -> dict[str, Any]:
        """Predict quality class for a single listing text.

        Falls back to rule-based scoring if the model is not trained.
        """
        if self._is_trained and self._pipeline is not None:
            return self._predict_ml(text)
        return self._predict_rules(text)

    def predict_batch(self, texts: list[str]) -> list[dict[str, Any]]:
        """Predict quality for a batch of listing texts."""
        return [self.predict(t) for t in texts]

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _predict_ml(self, text: str) -> dict[str, Any]:
        """ML-based prediction using the trained pipeline."""
        proba = self._pipeline.predict_proba([text])[0]  # type: ignore[union-attr]
        classes = self._pipeline.classes_  # type: ignore[union-attr]
        class_probs = dict(zip(classes, proba.tolist()))
        max_idx = max(range(len(proba)), key=lambda i: proba[i])
        predicted = classes[max_idx]
        return {
            "label": predicted,
            "confidence": float(max(proba)),
            "probabilities": class_probs,
            "method": "ml",
        }

    def _predict_rules(self, text: str) -> dict[str, Any]:
        """Rule-based heuristic prediction.

        Scores the text on several quality signals and maps the
        aggregate score to a quality label.
        """
        score = self._compute_rule_score(text)
        if score >= QUALITY_THRESHOLDS["high"]:
            label = "high"
        elif score >= QUALITY_THRESHOLDS["low"]:
            label = "medium"
        else:
            label = "low"
        return {
            "label": label,
            "confidence": score,
            "probabilities": {},
            "method": "rules",
        }

    @staticmethod
    def _compute_rule_score(text: str) -> float:
        """Heuristic quality score in [0, 1] based on text features."""
        if not text:
            return 0.0

        words = text.split()
        word_count = len(words)
        char_count = len(text)

        # Length signals
        length_score = min(word_count / 50.0, 1.0) * 0.3

        # Vocabulary richness (unique word ratio)
        unique_ratio = len(set(w.lower() for w in words)) / max(word_count, 1)
        vocab_score = unique_ratio * 0.25

        # Sentence structure (proxy via punctuation density)
        punct_count = sum(1 for c in text if c in ".!?,;:")
        punct_density = punct_count / max(char_count, 1)
        structure_score = min(punct_density * 50, 1.0) * 0.2

        # Capitalization quality (not all caps, not all lower)
        alpha = [c for c in text if c.isalpha()]
        if alpha:
            upper_ratio = sum(1 for c in alpha if c.isupper()) / len(alpha)
            cap_score = (1.0 - abs(upper_ratio - 0.05) * 5) * 0.15
            cap_score = max(cap_score, 0.0)
        else:
            cap_score = 0.0

        # Has numeric content (prices, dimensions)
        has_numbers = any(c.isdigit() for c in text)
        num_score = 0.1 if has_numbers else 0.0

        return min(length_score + vocab_score + structure_score + cap_score + num_score, 1.0)
