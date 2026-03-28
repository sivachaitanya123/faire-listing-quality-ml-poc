"""End-to-end listing quality analysis pipeline.

Orchestrates feature extraction, text classification, quality scoring,
duplicate detection, and improvement recommendations.
"""

from __future__ import annotations

import logging
from typing import Any

from config import SIMILARITY_THRESHOLD, LOG_LEVEL
from src.feature_engineering import extract_features
from src.text_classifier import ListingTextClassifier
from src.quality_scorer import QualityScorer

logger = logging.getLogger(__name__)
logging.basicConfig(level=getattr(logging, LOG_LEVEL, logging.INFO))


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine similarity between two vectors."""
    import math
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def _listing_to_text(listing: dict[str, Any]) -> str:
    """Combine listing title and description into a single text."""
    title = listing.get("title", "")
    desc = listing.get("description", "")
    return f"{title}. {desc}".strip()


def _simple_embedding(text: str, dim: int = 64) -> list[float]:
    """Generate a simple hash-based embedding for duplicate detection.

    This is a lightweight fallback when sentence-transformers is not
    available. Production systems should use proper embeddings.
    """
    vec = [0.0] * dim
    for i, ch in enumerate(text.lower()):
        idx = ord(ch) % dim
        vec[idx] += 1.0 / (1 + i * 0.01)
    # Normalize
    norm = max(sum(v * v for v in vec) ** 0.5, 1e-8)
    return [v / norm for v in vec]


class ListingQualityPipeline:
    """End-to-end pipeline for listing quality analysis.

    Parameters
    ----------
    keywords : list[str] | None
        Marketplace keywords for density scoring.
    similarity_threshold : float
        Cosine similarity threshold for duplicate detection.
    """

    def __init__(
        self,
        keywords: list[str] | None = None,
        similarity_threshold: float = SIMILARITY_THRESHOLD,
    ) -> None:
        self.keywords = keywords or []
        self.similarity_threshold = similarity_threshold
        self.classifier = ListingTextClassifier()
        self.scorer = QualityScorer()
        self._embeddings: list[tuple[str, list[float]]] = []

    def analyze(self, listing: dict[str, Any]) -> dict[str, Any]:
        """Run full analysis on a single listing.

        Returns
        -------
        dict with keys: listing_id, features, classification,
        quality_score, recommendations, duplicates.
        """
        listing_id = listing.get("id", "unknown")
        logger.info("Analyzing listing %s", listing_id)

        # Step 1: Feature extraction
        features = extract_features(listing, self.keywords)

        # Step 2: Text classification
        text = _listing_to_text(listing)
        classification = self.classifier.predict(text)

        # Step 3: Quality scoring
        quality_score = self.scorer.score(listing, features)

        # Step 4: Recommendations
        recommendations = self.scorer.recommend_improvements(quality_score)

        # Step 5: Duplicate detection
        embedding = _simple_embedding(text)
        duplicates = self._find_duplicates(listing_id, embedding)
        self._embeddings.append((listing_id, embedding))

        return {
            "listing_id": listing_id,
            "features": features,
            "classification": classification,
            "quality_score": quality_score,
            "recommendations": recommendations,
            "duplicates": duplicates,
        }

    def analyze_batch(self, listings: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Run analysis on a batch of listings."""
        results = []
        for listing in listings:
            results.append(self.analyze(listing))
        logger.info("Batch analysis complete: %d listings processed", len(results))
        return results

    def train_classifier(self, listings: list[dict[str, Any]], labels: list[str]) -> dict[str, Any]:
        """Train the text classifier on labeled listing data."""
        texts = [_listing_to_text(listing) for listing in listings]
        result = self.classifier.train(texts, labels)
        logger.info("Classifier trained: %s", result)
        return result

    def get_summary(self, results: list[dict[str, Any]]) -> dict[str, Any]:
        """Generate summary statistics for a batch of results."""
        if not results:
            return {"total": 0}

        labels = [r["quality_score"]["label"] for r in results]
        scores = [r["quality_score"]["composite_score"] for r in results]

        return {
            "total": len(results),
            "avg_score": round(sum(scores) / len(scores), 4),
            "high_count": labels.count("high"),
            "medium_count": labels.count("medium"),
            "low_count": labels.count("low"),
            "duplicate_pairs": sum(len(r["duplicates"]) for r in results),
        }

    def _find_duplicates(
        self, listing_id: str, embedding: list[float]
    ) -> list[dict[str, Any]]:
        """Find potential duplicates among previously seen listings."""
        duplicates = []
        for prev_id, prev_emb in self._embeddings:
            sim = cosine_similarity(embedding, prev_emb)
            if sim >= self.similarity_threshold:
                duplicates.append({
                    "duplicate_of": prev_id,
                    "similarity": round(sim, 4),
                })
        return duplicates
