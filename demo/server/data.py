from __future__ import annotations

import csv
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


MODEL_ORDER = (
    "TGAT_PLM",
    "TGAT",
    "TCCM_MIND",
    "NAML",
    "LSTUR",
    "NRMS",
    "NPA",
    "LightGCN",
    "Content",
    "RecentPopularity",
)
METRIC_COLUMNS = {
    "auc": "AUC",
    "mrr": "MRR",
    "ndcg10": "nDCG@10",
    "latency_ms": "eval_ms_per_impression",
}


class DataError(ValueError):
    """Raised when a notebook export is missing or invalid."""


class DataStore:
    """Read-only adapter over candidate, ranking, history, and metric exports."""

    def __init__(self, out_dir: Path):
        self.out_dir = out_dir.resolve()
        self.models = list(MODEL_ORDER)
        candidates_path = self.out_dir / "demo_candidates.csv"
        rankings_path = self.out_dir / "demo_rankings.csv"
        metrics_path = self.out_dir / "metrics_by_seed.csv"
        self._scenarios = self._read_candidates(candidates_path)
        self._read_rankings(rankings_path)
        self._history = self._read_history(self.out_dir / "demo_history.csv")
        self._metrics = self._read_metrics(metrics_path)

    @staticmethod
    def _open_csv(path: Path, required: set[str]):
        if not path.is_file():
            raise DataError(
                f"Missing {path}. Export top-K model rankings from the notebook "
                "using export_demo_rankings.py; no training is required."
            )
        try:
            file = path.open(encoding="utf-8-sig", newline="")
        except OSError as exc:
            raise DataError(f"Cannot read {path}: {exc}") from exc
        reader = csv.DictReader(file)
        missing = required - set(reader.fieldnames or [])
        if missing:
            file.close()
            raise DataError(
                f"{path.name} is missing columns: {', '.join(sorted(missing))}"
            )
        return file, reader

    def _read_candidates(self, path: Path) -> dict[int, dict[str, Any]]:
        required = {
            "impression_id",
            "query_time",
            "user_id",
            "news_id",
            "title",
            "category",
            "clicked",
        }
        file, reader = self._open_csv(path, required)
        scenarios: dict[int, dict[str, Any]] = {}
        try:
            for row in reader:
                try:
                    scenario_id = int(row["impression_id"])
                    timestamp = int(row["query_time"])
                    label = int(row["clicked"])
                except (TypeError, ValueError) as exc:
                    raise DataError(f"Invalid candidate row in {path.name}: {row}") from exc
                if label not in (0, 1):
                    raise DataError(f"Invalid click label in impression {scenario_id}.")
                scenario = scenarios.setdefault(
                    scenario_id,
                    {
                        "id": scenario_id,
                        "u": row["user_id"],
                        "t": timestamp,
                        "it": [],
                        "clickable": [],
                        "base": {
                            model: {"top": [], "rk": []} for model in MODEL_ORDER
                        },
                    },
                )
                if scenario["u"] != row["user_id"] or scenario["t"] != timestamp:
                    raise DataError(f"Inconsistent metadata in impression {scenario_id}.")
                index = len(scenario["it"])
                scenario["it"].append([row["title"], row["category"], label])
                scenario["clickable"].append(index)
                for model in MODEL_ORDER:
                    scenario["base"][model]["rk"].append(0)
        finally:
            file.close()
        if len(scenarios) != 30:
            raise DataError(
                f"demo_candidates.csv must contain 30 impressions, found {len(scenarios)}."
            )
        for scenario in scenarios.values():
            scenario["n"] = len(scenario["it"])
            if not scenario["n"]:
                raise DataError(f"Impression {scenario['id']} has no candidates.")
        return scenarios

    def _read_rankings(self, path: Path) -> None:
        required = {"impression_id", "candidate_index", "model", "score", "rank"}
        file, reader = self._open_csv(path, required)
        seen: set[tuple[int, int, str]] = set()
        try:
            for row in reader:
                try:
                    scenario_id = int(row["impression_id"])
                    candidate_index = int(row["candidate_index"])
                    rank = int(row["rank"])
                    score = float(row["score"])
                except (TypeError, ValueError) as exc:
                    raise DataError(f"Invalid ranking row in {path.name}: {row}") from exc
                model = row["model"]
                if model not in MODEL_ORDER or not math.isfinite(score):
                    raise DataError(f"Invalid model or score in {path.name}: {row}")
                scenario = self._scenarios.get(scenario_id)
                if scenario is None or not 0 <= candidate_index < scenario["n"]:
                    raise DataError(f"Ranking row references an unknown candidate: {row}")
                key = (scenario_id, candidate_index, model)
                if key in seen:
                    raise DataError(f"Duplicate candidate ranking: {key}")
                if not 1 <= rank <= scenario["n"]:
                    raise DataError(f"Invalid rank in {path.name}: {row}")
                seen.add(key)
                scenario["base"][model]["rk"][candidate_index] = rank
        finally:
            file.close()

        for scenario in self._scenarios.values():
            for model in MODEL_ORDER:
                ranks = scenario["base"][model]["rk"]
                if sorted(ranks) != list(range(1, scenario["n"] + 1)):
                    raise DataError(
                        f"Missing or invalid {model} ranks in impression {scenario['id']}."
                    )
                scenario["base"][model]["top"] = sorted(
                    range(scenario["n"]), key=ranks.__getitem__
                )[:10]

    def _read_history(self, path: Path) -> dict[int, dict[str, list[dict[str, Any]]]]:
        history: dict[int, dict[str, list[dict[str, Any]]]] = {}
        if not path.is_file():
            return history
        file, reader = self._open_csv(
            path, {"impression_id", "source", "title", "timestamp"}
        )
        try:
            for row in reader:
                try:
                    scenario_id = int(row["impression_id"])
                    timestamp = int(row["timestamp"]) if row["timestamp"] else None
                except (TypeError, ValueError) as exc:
                    raise DataError("demo_history.csv contains an invalid id/timestamp.") from exc
                if scenario_id not in self._scenarios:
                    continue
                if row["source"] not in {"History", "observed_click"}:
                    raise DataError(f"Unknown history source: {row['source']!r}")
                if row["source"] == "History" and timestamp is not None:
                    raise DataError("History rows must not claim an individual timestamp.")
                if row["source"] == "observed_click" and timestamp is None:
                    raise DataError("Observed graph clicks must include a timestamp.")
                scenario_time = self._scenarios[scenario_id]["t"]
                if timestamp is not None and timestamp >= scenario_time:
                    raise DataError(
                        f"History timestamp {timestamp} is not before impression {scenario_id}."
                    )
                entry = {
                    "news_id": row.get("news_id", ""),
                    "title": row["title"],
                    "timestamp": timestamp,
                }
                key = "history" if row["source"] == "History" else "observed_clicks"
                history.setdefault(
                    scenario_id, {"history": [], "observed_clicks": []}
                )[key].append(entry)
        finally:
            file.close()
        for groups in history.values():
            groups["observed_clicks"].sort(
                key=lambda entry: entry["timestamp"], reverse=True
            )
        return history

    @staticmethod
    def _number(row: dict[str, str], column: str, context: str) -> float | None:
        raw = row.get(column, "")
        if raw == "":
            return None
        try:
            value = float(raw)
        except (TypeError, ValueError) as exc:
            raise DataError(f"Invalid {column} value in {context}: {raw!r}") from exc
        return value if math.isfinite(value) else None

    def _read_metrics(self, path: Path) -> list[dict[str, Any]]:
        required = {"model", "seed", *METRIC_COLUMNS.values()}
        file, reader = self._open_csv(path, required)
        rows: list[dict[str, Any]] = []
        try:
            for raw in reader:
                model = raw["model"]
                if model not in MODEL_ORDER:
                    continue
                item: dict[str, Any] = {"model": model, "seed": raw["seed"]}
                for key, column in METRIC_COLUMNS.items():
                    item[key] = self._number(raw, column, f"model {model}")
                rows.append(item)
        finally:
            file.close()
        present = {row["model"] for row in rows}
        missing = set(MODEL_ORDER) - present
        if missing:
            raise DataError(
                "metrics_by_seed.csv has no rows for: " + ", ".join(sorted(missing))
            )
        return rows

    def list_scenarios(self) -> list[dict[str, Any]]:
        return [
            {
                "id": scenario_id,
                "user": scenario["u"],
                "timestamp": scenario["t"],
                "time_utc": datetime.fromtimestamp(
                    scenario["t"], tz=timezone.utc
                ).isoformat(),
                "candidate_count": scenario["n"],
            }
            for scenario_id, scenario in sorted(self._scenarios.items())
        ]

    def scenario(self, scenario_id: int, reveal: bool = False) -> dict[str, Any]:
        scenario = self._get_scenario(scenario_id)
        items = []
        for index, (title, category, label) in enumerate(scenario["it"]):
            item = {"index": index, "title": title, "category": category}
            if reveal:
                item["clicked"] = bool(label)
            items.append(item)
        return {
            "id": scenario_id,
            "user": scenario["u"],
            "timestamp": scenario["t"],
            "time_utc": datetime.fromtimestamp(
                scenario["t"], tz=timezone.utc
            ).isoformat(),
            "candidate_count": scenario["n"],
            "clickable": scenario["clickable"],
            "items": items,
            "history": self._history.get(
                scenario_id, {"history": [], "observed_clicks": []}
            ),
            "models": self.models,
            "base": {
                model: {
                    "top": scenario["base"][model]["top"],
                    "rank_by_candidate": scenario["base"][model]["rk"],
                }
                for model in self.models
            },
            "labels_revealed": reveal,
        }

    def recommendation(
        self, scenario_id: int, model: str, reveal: bool = False
    ) -> dict[str, Any]:
        scenario = self._get_scenario(scenario_id)
        if model not in self.models:
            raise KeyError(f"Unknown model: {model}")
        candidates = scenario["it"]
        ranks = scenario["base"][model]["rk"]
        recommendations = [
            {
                "index": index,
                "rank": rank,
                "title": candidates[index][0],
                "category": candidates[index][1],
            }
            for rank, index in enumerate(scenario["base"][model]["top"][:8], start=1)
        ]
        result: dict[str, Any] = {
            "scenario": scenario_id,
            "model": model,
            "recommendations": recommendations,
            "ranking_note": (
                "Xếp hạng gốc tại thời điểm impression; mở bài chỉ để xem nội dung, "
                "không mô phỏng click và không tính lại điểm."
            ),
        }
        if reveal:
            result["actual_click_ranks"] = [
                {
                    "index": index,
                    "title": title,
                    "rank": ranks[index],
                }
                for index, (title, _, label) in enumerate(candidates)
                if label == 1
            ]
        return result

    def metrics(self) -> dict[str, Any]:
        return {
            "models": [
                {
                    "model": model,
                    "seeds": [
                        row for row in self._metrics if row["model"] == model
                    ],
                    "mean": {
                        key: self._mean(
                            [row[key] for row in self._metrics if row["model"] == model]
                        )
                        for key in METRIC_COLUMNS
                    },
                }
                for model in self.models
            ],
            "source": "metrics_by_seed.csv",
        }

    @staticmethod
    def _mean(values: list[float | None]) -> float | None:
        valid = [value for value in values if value is not None]
        return sum(valid) / len(valid) if valid else None

    def _get_scenario(self, scenario_id: int) -> dict[str, Any]:
        try:
            return self._scenarios[scenario_id]
        except KeyError as exc:
            raise KeyError(f"Unknown scenario id: {scenario_id}") from exc


def discover_out_dir(project_root: Path) -> Path:
    configured = os.environ.get("MIND_OUT")
    if configured:
        return Path(configured)
    candidates = sorted(
        project_root.glob("results/mind_tgat_v2_*/**/demo_rankings.csv"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if candidates:
        return candidates[0].parent
    return project_root / "results"
