"""Tests for the Faire Listing Quality ML Pipeline."""

from __future__ import annotations

import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.feature_engineering import (
    compute_text_stats,
    compute_attribute_completeness,
    compute_keyword_density,
    extract_features,
)
from src.text_classifier import ListingTextClassifier
from src.quality_scorer import QualityScorer
from src.pipeline import (
    ListingQualityPipeline,
    cosine_similarity,
    _simple_embedding,
    _listing_to_text,
)


# ---------------------------------------------------------------------------
# Sample data
# ---------------------------------------------------------------------------

HIGH_QUALITY_LISTING = {
    "id": "hq_001",
    "title": "Handmade Ceramic Mug - Artisan Coffee Cup 12oz Blue Glaze",
    "description": (
        "Beautiful handcrafted ceramic mug perfect for your morning coffee or tea. "
        "Each piece is individually wheel-thrown and glazed with food-safe materials. "
        "Holds 12 ounces comfortably. Microwave and dishwasher safe. "
        "Available in blue, green, and natural clay finishes. "
        "Made in our Portland, Oregon studio by experienced artisans."
    ),
    "category": "Home > Kitchen > Drinkware > Mugs",
    "price": 28.00,
    "brand": "Portland Pottery Co",
    "material": "Stoneware ceramic",
    "dimensions": "4.5 x 3.5 x 3.5 inches",
    "images": ["front.jpg", "side.jpg", "detail.jpg"],
}

LOW_QUALITY_LISTING = {
    "id": "lq_001",
    "title": "mug",
    "description": "nice mug",
    "category": "",
    "price": None,
    "brand": "",
    "material": "",
    "dimensions": "",
    "images": [],
}

KEYWORDS = ["handmade", "ceramic", "artisan", "kitchen", "wholesale"]


# ---------------------------------------------------------------------------
# Feature engineering tests
# ---------------------------------------------------------------------------

class TestTextStats:
    def test_empty_string(self):
        stats = compute_text_stats("")
        assert stats["char_count"] == 0
        assert stats["word_count"] == 0

    def test_normal_text(self):
        stats = compute_text_stats("Hello world. This is a test.")
        assert stats["word_count"] == 6
        assert stats["sentence_count"] == 2
        assert stats["char_count"] > 0

    def test_uppercase_ratio(self):
        stats = compute_text_stats("HELLO WORLD")
        assert stats["uppercase_ratio"] == 1.0

        stats_lower = compute_text_stats("hello world")
        assert stats_lower["uppercase_ratio"] == 0.0


class TestAttributeCompleteness:
    def test_complete_listing(self):
        score = compute_attribute_completeness(HIGH_QUALITY_LISTING)
        assert score == 1.0

    def test_incomplete_listing(self):
        score = compute_attribute_completeness(LOW_QUALITY_LISTING)
        assert score < 0.5

    def test_empty_listing(self):
        score = compute_attribute_completeness({})
        assert score == 0.0


class TestKeywordDensity:
    def test_with_keywords(self):
        density = compute_keyword_density(
            "This handmade ceramic mug is artisan crafted", KEYWORDS
        )
        assert density > 0.0

    def test_no_keywords(self):
        density = compute_keyword_density("random text here", KEYWORDS)
        assert density == 0.0

    def test_empty_text(self):
        density = compute_keyword_density("", KEYWORDS)
        assert density == 0.0

    def test_no_keyword_list(self):
        density = compute_keyword_density("some text", None)
        assert density == 0.0


class TestExtractFeatures:
    def test_high_quality_features(self):
        features = extract_features(HIGH_QUALITY_LISTING, KEYWORDS)
        assert features["title_adequate"] is True
        assert features["desc_adequate"] is True
        assert features["has_price"] is True
        assert features["has_images"] is True
        assert features["attribute_completeness"] == 1.0

    def test_low_quality_features(self):
        features = extract_features(LOW_QUALITY_LISTING, KEYWORDS)
        assert features["title_adequate"] is False
        assert features["desc_adequate"] is False
        assert features["has_price"] is False
        assert features["has_images"] is False


# ---------------------------------------------------------------------------
# Text classifier tests
# ---------------------------------------------------------------------------

class TestTextClassifier:
    def test_rule_based_high_quality(self):
        clf = ListingTextClassifier()
        result = clf.predict(_listing_to_text(HIGH_QUALITY_LISTING))
        assert result["method"] == "rules"
        assert result["label"] in ("high", "medium")
        assert 0.0 <= result["confidence"] <= 1.0

    def test_rule_based_low_quality(self):
        clf = ListingTextClassifier()
        result = clf.predict("mug. nice mug")
        assert result["method"] == "rules"
        assert result["label"] == "low"

    def test_empty_text(self):
        clf = ListingTextClassifier()
        result = clf.predict("")
        assert result["label"] == "low"
        assert result["confidence"] == 0.0

    def test_batch_prediction(self):
        clf = ListingTextClassifier()
        results = clf.predict_batch(["good product", "bad"])
        assert len(results) == 2

    def test_training_and_ml_prediction(self):
        clf = ListingTextClassifier()
        texts = [
            "Beautiful handmade ceramic mug with detailed glazing and artisan finish",
            "Organic cotton throw blanket soft and cozy for living room decor",
            "Premium quality leather wallet with RFID blocking technology",
            "mug",
            "thing",
            "stuff for sale",
        ]
        labels = ["high", "high", "high", "low", "low", "low"]
        result = clf.train(texts, labels)
        assert result["n_samples"] == 6
        assert clf.is_trained is True

        pred = clf.predict("Handcrafted ceramic vase with beautiful blue glaze")
        assert pred["method"] == "ml"
        assert pred["label"] in clf.LABELS


# ---------------------------------------------------------------------------
# Quality scorer tests
# ---------------------------------------------------------------------------

class TestQualityScorer:
    def test_high_quality_score(self):
        scorer = QualityScorer()
        features = extract_features(HIGH_QUALITY_LISTING, KEYWORDS)
        result = scorer.score(HIGH_QUALITY_LISTING, features)
        assert result["composite_score"] > 0.5
        assert result["label"] in ("high", "medium")
        assert "dimensions" in result

    def test_low_quality_score(self):
        scorer = QualityScorer()
        features = extract_features(LOW_QUALITY_LISTING, KEYWORDS)
        result = scorer.score(LOW_QUALITY_LISTING, features)
        assert result["composite_score"] < 0.5
        assert result["label"] == "low"

    def test_recommendations(self):
        scorer = QualityScorer()
        features = extract_features(LOW_QUALITY_LISTING, KEYWORDS)
        result = scorer.score(LOW_QUALITY_LISTING, features)
        recs = scorer.recommend_improvements(result)
        assert len(recs) > 0
        assert isinstance(recs[0], str)

    def test_good_listing_recommendations(self):
        scorer = QualityScorer()
        features = extract_features(HIGH_QUALITY_LISTING, KEYWORDS)
        result = scorer.score(HIGH_QUALITY_LISTING, features)
        recs = scorer.recommend_improvements(result)
        assert len(recs) >= 1  # At least the "quality is strong" message


# ---------------------------------------------------------------------------
# Pipeline tests
# ---------------------------------------------------------------------------

class TestCosineSimlarity:
    def test_identical_vectors(self):
        vec = [1.0, 2.0, 3.0]
        assert abs(cosine_similarity(vec, vec) - 1.0) < 1e-6

    def test_orthogonal_vectors(self):
        a = [1.0, 0.0]
        b = [0.0, 1.0]
        assert abs(cosine_similarity(a, b)) < 1e-6

    def test_zero_vector(self):
        assert cosine_similarity([0, 0], [1, 1]) == 0.0


class TestSimpleEmbedding:
    def test_produces_vector(self):
        emb = _simple_embedding("hello world")
        assert len(emb) == 64
        assert isinstance(emb[0], float)

    def test_similar_texts_similar_embeddings(self):
        e1 = _simple_embedding("handmade ceramic mug blue")
        e2 = _simple_embedding("handmade ceramic mug green")
        sim = cosine_similarity(e1, e2)
        assert sim > 0.8

    def test_different_texts_lower_similarity(self):
        e1 = _simple_embedding("handmade ceramic mug")
        e2 = _simple_embedding("xyz totally different product 999")
        sim = cosine_similarity(e1, e2)
        assert sim < 0.9


class TestPipeline:
    def test_single_analysis(self):
        pipeline = ListingQualityPipeline(keywords=KEYWORDS)
        result = pipeline.analyze(HIGH_QUALITY_LISTING)
        assert result["listing_id"] == "hq_001"
        assert "features" in result
        assert "classification" in result
        assert "quality_score" in result
        assert "recommendations" in result
        assert "duplicates" in result

    def test_batch_analysis(self):
        pipeline = ListingQualityPipeline(keywords=KEYWORDS)
        results = pipeline.analyze_batch([HIGH_QUALITY_LISTING, LOW_QUALITY_LISTING])
        assert len(results) == 2

    def test_duplicate_detection(self):
        dup_listing = dict(HIGH_QUALITY_LISTING)
        dup_listing["id"] = "dup_001"
        pipeline = ListingQualityPipeline(keywords=KEYWORDS, similarity_threshold=0.8)
        pipeline.analyze(HIGH_QUALITY_LISTING)
        result = pipeline.analyze(dup_listing)
        assert len(result["duplicates"]) > 0
        assert result["duplicates"][0]["duplicate_of"] == "hq_001"

    def test_summary(self):
        pipeline = ListingQualityPipeline(keywords=KEYWORDS)
        results = pipeline.analyze_batch([HIGH_QUALITY_LISTING, LOW_QUALITY_LISTING])
        summary = pipeline.get_summary(results)
        assert summary["total"] == 2
        assert "avg_score" in summary
        assert summary["high_count"] + summary["medium_count"] + summary["low_count"] == 2

    def test_empty_summary(self):
        pipeline = ListingQualityPipeline()
        summary = pipeline.get_summary([])
        assert summary["total"] == 0


class TestListingToText:
    def test_combines_title_and_description(self):
        text = _listing_to_text(HIGH_QUALITY_LISTING)
        assert "Handmade Ceramic Mug" in text
        assert "handcrafted" in text

    def test_empty_listing(self):
        text = _listing_to_text({})
        assert text == "."
