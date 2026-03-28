"""Faire Listing Quality ML Pipeline — CLI entry point.

Usage:
    python main.py --input sample_listings.json --output quality_report.json
    python main.py --demo
"""

from __future__ import annotations

import argparse
import json
import sys

from src.pipeline import ListingQualityPipeline


SAMPLE_LISTINGS = [
    {
        "id": "listing_001",
        "title": "Handmade Ceramic Mug - Artisan Coffee Cup 12oz",
        "description": (
            "Beautiful handcrafted ceramic mug perfect for your morning coffee or tea. "
            "Each piece is individually wheel-thrown and glazed with food-safe materials. "
            "Holds 12 ounces. Microwave and dishwasher safe. Available in blue, green, "
            "and natural clay finishes. Made in our Portland, Oregon studio."
        ),
        "category": "Home > Kitchen > Drinkware > Mugs",
        "price": 28.00,
        "brand": "Portland Pottery Co",
        "material": "Stoneware ceramic",
        "dimensions": "4.5 x 3.5 x 3.5 inches",
        "images": ["front.jpg", "side.jpg", "detail.jpg"],
    },
    {
        "id": "listing_002",
        "title": "mug",
        "description": "nice mug for sale",
        "category": "",
        "price": None,
        "brand": "",
        "material": "",
        "dimensions": "",
        "images": [],
    },
    {
        "id": "listing_003",
        "title": "Handmade Ceramic Mug - Artisan Coffee Cup 12oz",
        "description": (
            "Beautiful handcrafted ceramic mug perfect for your morning coffee or tea. "
            "Each piece is individually wheel-thrown and glazed with food-safe materials. "
            "Holds 12 ounces. Microwave and dishwasher safe."
        ),
        "category": "Home > Kitchen > Drinkware",
        "price": 28.00,
        "brand": "Portland Pottery Co",
        "material": "Stoneware ceramic",
        "dimensions": "4.5 x 3.5 x 3.5 inches",
        "images": ["front.jpg", "side.jpg"],
    },
]

MARKETPLACE_KEYWORDS = [
    "handmade", "artisan", "ceramic", "organic", "sustainable",
    "wholesale", "retail", "home decor", "kitchen", "gift",
]


def run_demo() -> dict:
    """Run the pipeline on sample listings and return results."""
    pipeline = ListingQualityPipeline(keywords=MARKETPLACE_KEYWORDS)
    results = pipeline.analyze_batch(SAMPLE_LISTINGS)
    summary = pipeline.get_summary(results)
    return {"results": results, "summary": summary}


def main() -> None:
    parser = argparse.ArgumentParser(description="Faire Listing Quality ML Pipeline")
    parser.add_argument("--input", help="Path to JSON file with listings")
    parser.add_argument("--output", help="Path to write quality report JSON")
    parser.add_argument("--demo", action="store_true", help="Run demo with sample data")
    args = parser.parse_args()

    if args.demo:
        report = run_demo()
    elif args.input:
        with open(args.input, "r") as f:
            listings = json.load(f)
        pipeline = ListingQualityPipeline(keywords=MARKETPLACE_KEYWORDS)
        results = pipeline.analyze_batch(listings)
        summary = pipeline.get_summary(results)
        report = {"results": results, "summary": summary}
    else:
        parser.print_help()
        sys.exit(1)

    if args.output:
        with open(args.output, "w") as f:
            json.dump(report, f, indent=2)
        print(f"Report written to {args.output}")
    else:
        print(json.dumps(report, indent=2))

    # Print summary
    summary = report["summary"]
    print(f"\n--- Quality Summary ---")
    print(f"Total listings: {summary['total']}")
    print(f"Average score:  {summary['avg_score']}")
    print(f"High quality:   {summary['high_count']}")
    print(f"Medium quality: {summary['medium_count']}")
    print(f"Low quality:    {summary['low_count']}")
    print(f"Duplicate pairs: {summary['duplicate_pairs']}")


if __name__ == "__main__":
    main()
