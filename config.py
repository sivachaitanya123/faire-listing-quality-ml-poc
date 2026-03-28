"""Configuration for the Faire Listing Quality ML Pipeline."""

import os

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# ---------------------------------------------------------------------------
# Quality classification thresholds
# ---------------------------------------------------------------------------
QUALITY_THRESHOLDS = {
    "high": float(os.getenv("HIGH_QUALITY_THRESHOLD", 0.8)),
    "low": float(os.getenv("LOW_QUALITY_THRESHOLD", 0.4)),
}

# ---------------------------------------------------------------------------
# Scoring weights for composite quality score (must sum to 1.0)
# ---------------------------------------------------------------------------
SCORING_WEIGHTS = {
    "title_quality": 0.20,
    "description_quality": 0.25,
    "attribute_completeness": 0.20,
    "keyword_density": 0.15,
    "image_signals": 0.10,
    "category_match": 0.10,
}

# ---------------------------------------------------------------------------
# Duplicate / variant detection
# ---------------------------------------------------------------------------
SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", 0.85))

# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------
MIN_TITLE_LENGTH = 10
MIN_DESCRIPTION_LENGTH = 50
REQUIRED_ATTRIBUTES = [
    "title",
    "description",
    "category",
    "price",
    "brand",
    "material",
    "dimensions",
]

# ---------------------------------------------------------------------------
# Model settings
# ---------------------------------------------------------------------------
MODEL_NAME = os.getenv("MODEL_NAME", "tfidf_gradient_boosting")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
