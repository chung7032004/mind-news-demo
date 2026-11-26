import csv
import tempfile
import unittest
from pathlib import Path

from demo.server.data import DataStore, MODEL_ORDER


class DataStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.out_dir = Path(self.temp.name)
        with (self.out_dir / "demo_candidates.csv").open(
            "w", encoding="utf-8", newline=""
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=[
                    "impression_id",
                    "query_time",
                    "user_id",
                    "news_id",
                    "title",
                    "category",
                    "clicked",
                ],
            )
            writer.writeheader()
            for scenario in range(30):
                for index in range(3):
                    writer.writerow(
                        {
                            "impression_id": 41 + scenario,
                            "query_time": 1573817385 + scenario,
                            "user_id": f"U{scenario}",
                            "news_id": f"N{index}",
                            "title": f"Article {index}",
                            "category": "news",
                            "clicked": int(index == 0),
                        }
                    )

        with (self.out_dir / "demo_rankings.csv").open(
            "w", encoding="utf-8", newline=""
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=[
                    "impression_id",
                    "candidate_index",
                    "model",
                    "score",
                    "rank",
                ],
            )
            writer.writeheader()
            for scenario in range(30):
                for model in MODEL_ORDER:
                    for index, rank in enumerate((2, 3, 1)):
                        writer.writerow(
                            {
                                "impression_id": 41 + scenario,
                                "candidate_index": index,
                                "model": model,
                                "score": 1 / rank,
                                "rank": rank,
                            }
                        )

        with (self.out_dir / "metrics_by_seed.csv").open(
            "w", encoding="utf-8", newline=""
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=[
                    "model",
                    "seed",
                    "AUC",
                    "MRR",
                    "nDCG@10",
                    "eval_ms_per_impression",
                ],
            )
            writer.writeheader()
            for index, model in enumerate(MODEL_ORDER):
                writer.writerow(
                    {
                        "model": model,
                        "seed": 42,
                        "AUC": 0.6 + index / 100,
                        "MRR": 0.3,
                        "nDCG@10": 0.4,
                        "eval_ms_per_impression": 1.25,
                    }
                )

        with (self.out_dir / "demo_history.csv").open(
            "w", encoding="utf-8", newline=""
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=["impression_id", "source", "news_id", "title", "timestamp"],
            )
            writer.writeheader()
            writer.writerows(
                [
                    {
                        "impression_id": 41,
                        "source": "History",
                        "news_id": "N-old",
                        "title": "Article without event time",
                        "timestamp": "",
                    },
                    {
                        "impression_id": 41,
                        "source": "observed_click",
                        "news_id": "N-recent",
                        "title": "Earlier graph click",
                        "timestamp": 1573817000,
                    },
                ]
            )
        self.store = DataStore(self.out_dir)

    def tearDown(self):
        self.temp.cleanup()

    def test_labels_are_hidden_until_explicit_reveal(self):
        hidden = self.store.scenario(41)
        shown = self.store.scenario(41, reveal=True)

        self.assertNotIn("clicked", hidden["items"][0])
        self.assertTrue(shown["items"][0]["clicked"])
        self.assertEqual(len(hidden["base"]), 10)

    def test_top_k_is_original_impression_ranking(self):
        result = self.store.recommendation(41, "TGAT_PLM")

        self.assertEqual(
            [(item["index"], item["rank"]) for item in result["recommendations"]],
            [(2, 1), (0, 2), (1, 3)],
        )
        self.assertIn("không mô phỏng click", result["ranking_note"])

    def test_reveal_returns_original_log_click_rank(self):
        result = self.store.recommendation(41, "TGAT_PLM", reveal=True)

        self.assertEqual(
            result["actual_click_ranks"],
            [{"index": 0, "title": "Article 0", "rank": 2}],
        )

    def test_metrics_use_source_csv_and_do_not_round(self):
        result = self.store.metrics()

        self.assertEqual(len(result["models"]), 10)
        self.assertEqual(result["source"], "metrics_by_seed.csv")
        self.assertEqual(result["models"][0]["mean"]["latency_ms"], 1.25)
        self.assertEqual(result["models"][0]["seeds"][0]["seed"], "42")

    def test_scenario_returns_history_with_missing_times_separate(self):
        history = self.store.scenario(41)["history"]

        self.assertIsNone(history["history"][0]["timestamp"])
        self.assertEqual(history["observed_clicks"][0]["timestamp"], 1573817000)

    def test_missing_model_rank_fails_fast(self):
        path = self.out_dir / "demo_rankings.csv"
        with path.open(encoding="utf-8", newline="") as source:
            rows = list(csv.DictReader(source))
        rows = [
            row
            for row in rows
            if not (
                row["impression_id"] == "41"
                and row["candidate_index"] == "0"
                and row["model"] == "TGAT_PLM"
            )
        ]
        with path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(
                file,
                fieldnames=[
                    "impression_id",
                    "candidate_index",
                    "model",
                    "score",
                    "rank",
                ],
            )
            writer.writeheader()
            writer.writerows(rows)

        with self.assertRaisesRegex(ValueError, "Missing or invalid TGAT_PLM ranks"):
            DataStore(self.out_dir)


if __name__ == "__main__":
    unittest.main()
