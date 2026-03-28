# Faire Listing Quality ML Pipeline

An NLP-based machine learning pipeline for evaluating and improving product listing quality on an e-commerce marketplace. This system classifies listing quality, scores completeness across multiple dimensions, detects duplicate/variant products, and recommends improvements.

## Architecture

```
Raw Listings --> Feature Engineering --> Text Classifier --> Quality Scorer --> Recommendations
                                    |                   |
                                    v                   v
                              Duplicate Detection   Quality Report
```

## Components

- **Text Classifier** (`src/text_classifier.py`): Transformer-based NLP model for classifying product listing quality (high/medium/low) based on title, description, and attribute completeness.
- **Quality Scorer** (`src/quality_scorer.py`): Multi-dimensional scoring engine evaluating text clarity, attribute coverage, description length, keyword density, and image metadata signals.
- **Feature Engineering** (`src/feature_engineering.py`): Extracts structured features from raw listing data including text statistics, attribute completeness ratios, and embedding vectors.
- **Pipeline** (`src/pipeline.py`): End-to-end orchestration combining feature extraction, classification, scoring, and recommendation generation.

## Key Features

- NLP-based listing text classification using TF-IDF + gradient boosting (production) with transformer upgrade path
- Multi-dimensional quality scoring across 6 quality dimensions
- Product duplicate and variant detection via embedding cosine similarity
- Actionable improvement recommendations based on quality gaps
- Human-in-the-loop feedback integration for model refinement

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Copy environment config
cp .env.example .env

# Run the pipeline
python main.py --input sample_listings.json --output quality_report.json

# Run tests
pytest tests/ -v
```

## Configuration

See `config.py` for model parameters, quality thresholds, and scoring weights. Key settings:

- `QUALITY_THRESHOLDS`: Score boundaries for high/medium/low classification
- `SCORING_WEIGHTS`: Dimension weights for composite quality score
- `SIMILARITY_THRESHOLD`: Cosine similarity cutoff for duplicate detection

## Tech Stack

- Python 3.10+
- scikit-learn, numpy, pandas
- sentence-transformers (for embedding-based similarity)
- pytest for testing
