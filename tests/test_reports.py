import sqlite3
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from reports import build_pdf_report, load_product_sentiment_rankings


class ProductSentimentRankingTests(unittest.TestCase):
    def test_rankings_apply_minimum_review_count_and_sentiment_rates(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            database_path = Path(temporary_directory) / "reviews.sqlite"
            connection = sqlite3.connect(database_path)
            try:
                connection.execute(
                    "CREATE TABLE Reviews (ProductId TEXT, Score INTEGER)"
                )
                rows = (
                    [("positive_best", 5)] * 10
                    + [("positive_second", 4)] * 9
                    + [("positive_second", 5)]
                    + [("negative_best", 1)] * 10
                    + [("negative_second", 2)] * 5
                    + [("negative_second", 3)] * 5
                    + [("below_threshold", 5)] * 9
                )
                connection.executemany(
                    "INSERT INTO Reviews (ProductId, Score) VALUES (?, ?)",
                    rows,
                )
                connection.commit()
            finally:
                connection.close()

            positive, negative = load_product_sentiment_rankings(
                str(database_path),
                minimum_reviews=10,
            )

        self.assertEqual(positive.iloc[0]["ProductId"], "positive_best")
        self.assertEqual(positive.iloc[0]["positive_rate"], 100)
        self.assertEqual(negative.iloc[0]["ProductId"], "negative_best")
        self.assertEqual(negative.iloc[0]["negative_rate"], 100)
        self.assertNotIn("below_threshold", positive["ProductId"].to_list())
        self.assertNotIn("below_threshold", negative["ProductId"].to_list())


class PdfReportTests(unittest.TestCase):
    def test_pdf_report_is_generated_with_available_analyses(self):
        summary = pd.Series(
            {
                "total_reviews": 30,
                "product_count": 3,
                "average_rating": 4.0,
                "satisfaction_rate": 60.0,
                "rated_reviews": 30,
            }
        )
        sentiments = pd.DataFrame(
            {
                "sentiment": ["Négatif", "Neutre", "Positif"],
                "reviews": [6, 6, 18],
            }
        )
        monthly_reviews = pd.DataFrame(
            {
                "month": pd.to_datetime(["2025-01-01", "2025-02-01"]),
                "reviews": [10, 20],
            }
        )
        positive = pd.DataFrame(
            {
                "ProductId": ["positive_product"],
                "rated_reviews": [10],
                "average_rating": [4.8],
                "positive_reviews": [9],
                "positive_rate": [90.0],
            }
        )
        negative = pd.DataFrame(
            {
                "ProductId": ["negative_product"],
                "rated_reviews": [10],
                "average_rating": [1.5],
                "negative_reviews": [8],
                "negative_rate": [80.0],
            }
        )
        products_to_improve = pd.DataFrame(
            {
                "ProductId": ["negative_product"],
                "rated_reviews": [10],
                "average_rating": [1.5],
                "satisfaction_rate": [20.0],
            }
        )

        pdf = build_pdf_report(
            summary,
            sentiments,
            monthly_reviews,
            products_to_improve,
            positive,
            negative,
            minimum_reviews=10,
            model_evaluation={
                "accuracy": 0.9,
                "precision_macro": 0.89,
                "recall_macro": 0.88,
                "f1_macro": 0.885,
                "class_names": ["Négatif", "Neutre", "Positif"],
                "confusion_matrix": [
                    [8, 1, 0],
                    [1, 7, 1],
                    [0, 1, 8],
                ],
            },
        )

        self.assertTrue(pdf.startswith(b"%PDF-"))
        self.assertTrue(pdf.rstrip().endswith(b"%%EOF"))


if __name__ == "__main__":
    unittest.main()
