import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from demo.server.demo_data import DemoData, DemoDataError


class StubLog:
    def __init__(self):
        self.user = np.asarray([1], dtype=np.int32)
        self.ts = np.asarray([100], dtype=np.int64)
        self.history = np.asarray([], dtype=np.int32)
        self.hptr = np.asarray([0, 0], dtype=np.int64)
        self.candidates = np.asarray([1, 2], dtype=np.int32)
        self.labels = np.asarray([1, 0], dtype=np.int8)
        self.cptr = np.asarray([0, 2], dtype=np.int64)

    def hist(self, row):
        return self.history[self.hptr[row] : self.hptr[row + 1]]

    def cand(self, row):
        return self.candidates[self.cptr[row] : self.cptr[row + 1]], self.labels[
            self.cptr[row] : self.cptr[row + 1]
        ]


class StubEngine:
    def __init__(self, out_dir):
        self.out_dir = out_dir
        self.seed = 42
        self.model_names = ["Content", "LightGCN"]
        self.namespace = {
            "CFG": SimpleNamespace(history_size=50),
            "dev_log": StubLog(),
            "news_to_idx": {"N1": 1, "N2": 2},
            "news_ids": ["<PAD>", "N1", "N2"],
            "news_titles": ["", "Article one", "Article two"],
            "news_features": np.asarray(
                [[0, 0], [1, 0], [0, 1]], dtype=np.float32
            ),
        }


class DemoDataTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.out_dir = Path(self.temp.name)
        self._write(
            "demo_impressions.csv",
            [
                "impression_id",
                "row",
                "user_id",
                "timestamp",
                "candidate_count",
                "history_count",
                "train_user",
            ],
            [
                {
                    "impression_id": 7,
                    "row": 0,
                    "user_id": "U7",
                    "timestamp": 100,
                    "candidate_count": 2,
                    "history_count": 0,
                    "train_user": 0,
                }
            ],
        )
        self._write(
            "demo_rankings.csv",
            [
                "impression_id",
                "candidate_index",
                "news_id",
                "model",
                "score",
                "rank",
                "clicked",
            ],
            [
                {
                    "impression_id": 7,
                    "candidate_index": 0,
                    "news_id": "N1",
                    "model": model,
                    "score": 0.9,
                    "rank": 1,
                    "clicked": 1,
                }
                for model in ("Content", "LightGCN")
            ]
            + [
                {
                    "impression_id": 7,
                    "candidate_index": 1,
                    "news_id": "N2",
                    "model": model,
                    "score": 0.1,
                    "rank": 2,
                    "clicked": 0,
                }
                for model in ("Content", "LightGCN")
            ],
        )
        self._write(
            "demo_history.csv",
            ["impression_id", "source", "news_id", "title", "timestamp"],
            [],
        )
        self._write(
            "articles.csv",
            ["node", "news_id", "title", "category"],
            [
                {"node": 1, "news_id": "N1", "title": "Article one", "category": "tech"},
                {"node": 2, "news_id": "N2", "title": "Article two", "category": "news"},
            ],
        )
        self._write(
            "metrics_by_seed.csv",
            ["model", "seed", "AUC", "MRR", "nDCG@5", "nDCG@10", "Recall@10"],
            [
                {
                    "model": model,
                    "seed": 42,
                    "AUC": 0.75,
                    "MRR": 1,
                    "nDCG@5": 1,
                    "nDCG@10": 1,
                    "Recall@10": 1,
                }
                for model in ("Content", "LightGCN")
            ],
        )
        (self.out_dir / "config.json").write_text('{"seed": 42}', encoding="utf-8")
        self.data = DemoData(StubEngine(self.out_dir))

    def tearDown(self):
        self.temp.cleanup()

    def _write(self, name, columns, rows):
        with (self.out_dir / name).open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)

    def test_cold_start_id_model_is_not_predicted(self):
        result = self.data.recommendations(7, ["Content", "LightGCN"], [])

        self.assertEqual(len(result["models"][0]["recommendations"]), 2)
        self.assertEqual(result["models"][1]["recommendations"], [])
        self.assertIn("chưa xuất hiện trong train", result["models"][1]["warning"])
        self.assertIsNone(self.data.analytics(7, ["Content", "LightGCN"])["actual_click_ranks"]["LightGCN"])

    def test_graph_history_at_impression_timestamp_is_rejected(self):
        self._write(
            "demo_history.csv",
            ["impression_id", "source", "news_id", "title", "timestamp"],
            [
                {
                    "impression_id": 7,
                    "source": "observed_click",
                    "news_id": "N2",
                    "title": "Article two",
                    "timestamp": 100,
                }
            ],
        )

        with self.assertRaisesRegex(DemoDataError, "không xảy ra trước"):
            DemoData(StubEngine(self.out_dir))


if __name__ == "__main__":
    unittest.main()
