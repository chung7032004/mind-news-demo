from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from .engine import Engine, MODEL_ORDER


METRICS = ("AUC", "MRR", "nDCG@5", "nDCG@10", "Recall@10")
ID_EMBEDDING_MODELS = {"NPA", "LSTUR", "LightGCN", "TCCM_MIND"}
MODEL_INFO = {
    "TGAT_PLM": {
        "name": "TGAT + PLM",
        "description": "TGAT theo thời gian với đặc trưng bài báo từ RoBERTa đóng băng.",
    },
    "TGAT": {
        "name": "TGAT",
        "description": "Đồ thị tương tác thời gian, đặc trưng nội dung TF-IDF/SVD.",
    },
    "NPA": {
        "name": "NPA",
        "description": "News Personalization with Attention, attention cá nhân hóa theo user.",
    },
    "NRMS": {
        "name": "NRMS",
        "description": "News Recommendation with Multi-Head Self-Attention.",
    },
    "LSTUR": {
        "name": "LSTUR",
        "description": "Lịch sử đọc tuần tự bằng GRU kết hợp biểu diễn user ngắn/dài hạn.",
    },
    "NAML": {
        "name": "NAML",
        "description": "Neural News Recommendation with Attentive Multi-View Learning.",
    },
    "LightGCN": {
        "name": "LightGCN",
        "description": "Collaborative filtering với embedding ID và lan truyền đồ thị.",
    },
    "TCCM_MIND": {
        "name": "TCCM-MIND",
        "description": "Ghép nội dung, độ phổ biến theo thời gian và độ mới của tin.",
    },
    "Content": {
        "name": "Content",
        "description": "Baseline tương đồng nội dung TF-IDF/SVD với lịch sử đọc.",
    },
    "RecentPopularity": {
        "name": "RecentPopularity",
        "description": "Baseline đếm click đồ thị trong 24 giờ trước thời điểm impression.",
    },
}


class DemoDataError(ValueError):
    """Raised when a pre-scored demo export is missing or invalid."""


class DemoData:
    def __init__(self, engine: Engine):
        self.engine = engine
        self.out_dir = engine.out_dir
        self.namespace = engine.namespace
        self.models = engine.model_names
        self.impressions = self._read_impressions()
        self.rankings = self._read_rankings()
        self.history = self._read_history()
        self.articles = self._read_articles()
        self.metrics = self._read_metrics()
        self.config = self._read_config()

    @staticmethod
    def _rows(path: Path, required: set[str]) -> list[dict[str, str]]:
        if not path.is_file():
            if path.name == "demo_rankings.csv":
                raise DemoDataError(
                    "Chưa có bảng điểm demo. Chạy "
                    "`python demo\\export_demo_rankings.py` trước khi mở web."
                )
            raise DemoDataError(f"Không tìm thấy tệp dữ liệu: {path}")
        try:
            with path.open(encoding="utf-8-sig", newline="") as file:
                reader = csv.DictReader(file)
                missing = required - set(reader.fieldnames or [])
                if missing:
                    raise DemoDataError(
                        f"{path.name} thiếu cột: {', '.join(sorted(missing))}"
                    )
                return list(reader)
        except OSError as exc:
            raise DemoDataError(f"Không đọc được {path}: {exc}") from exc

    def _read_impressions(self) -> dict[int, dict[str, Any]]:
        path = self.out_dir / "demo_impressions.csv"
        rows = self._rows(
            path,
            {
                "impression_id",
                "row",
                "user_id",
                "timestamp",
                "candidate_count",
                "history_count",
                "train_user",
            },
        )
        impressions: dict[int, dict[str, Any]] = {}
        for raw in rows:
            try:
                impression_id = int(raw["impression_id"])
                item = {
                    "id": impression_id,
                    "row": int(raw["row"]),
                    "user_id": raw["user_id"],
                    "timestamp": int(raw["timestamp"]),
                    "candidate_count": int(raw["candidate_count"]),
                    "history_count": int(raw["history_count"]),
                    "train_user": bool(int(raw["train_user"])),
                }
            except (TypeError, ValueError) as exc:
                raise DemoDataError(
                    f"ID hoặc timestamp không hợp lệ trong {path.name}: {raw}"
                ) from exc
            if impression_id in impressions or item["candidate_count"] < 1:
                raise DemoDataError(f"Impression {impression_id} bị trùng hoặc rỗng.")
            impressions[impression_id] = item
        if not impressions:
            raise DemoDataError("demo_impressions.csv không có impression nào.")
        return impressions

    def _read_rankings(self) -> dict[int, dict[str, list[dict[str, Any]]]]:
        path = self.out_dir / "demo_rankings.csv"
        rows = self._rows(
            path,
            {
                "impression_id",
                "candidate_index",
                "news_id",
                "model",
                "score",
                "rank",
                "clicked",
            },
        )
        rankings: dict[int, dict[str, dict[int, dict[str, Any]]]] = defaultdict(
            lambda: defaultdict(dict)
        )
        for raw in rows:
            try:
                impression_id = int(raw["impression_id"])
                index = int(raw["candidate_index"])
                score = float(raw["score"])
                rank = int(raw["rank"])
                clicked = int(raw["clicked"])
            except (TypeError, ValueError) as exc:
                raise DemoDataError(f"Điểm ranking không hợp lệ: {raw}") from exc
            model = raw["model"]
            if (
                impression_id not in self.impressions
                or model not in self.models
                or not math.isfinite(score)
                or clicked not in (0, 1)
            ):
                raise DemoDataError(f"Dòng ranking không hợp lệ: {raw}")
            entry = {
                "index": index,
                "news_id": raw["news_id"],
                "score": score,
                "rank": rank,
                "clicked": bool(clicked),
            }
            if index in rankings[impression_id][model]:
                raise DemoDataError(f"Candidate bị trùng trong ranking: {raw}")
            rankings[impression_id][model][index] = entry

        result: dict[int, dict[str, list[dict[str, Any]]]] = {}
        for impression_id, metadata in self.impressions.items():
            model_rankings: dict[str, list[dict[str, Any]]] = {}
            reference_candidates = None
            for model in self.models:
                items = rankings[impression_id].get(model, {})
                if sorted(items) != list(range(metadata["candidate_count"])):
                    raise DemoDataError(
                        f"Thiếu ranking {model} cho impression {impression_id}."
                    )
                ordered = [items[index] for index in range(metadata["candidate_count"])]
                candidates = [
                    (item["news_id"], item["clicked"]) for item in ordered
                ]
                if (
                    reference_candidates is not None
                    and candidates != reference_candidates
                ):
                    raise DemoDataError(
                        f"Candidate hoặc nhãn click không nhất quán ở impression {impression_id}."
                    )
                reference_candidates = candidates
                if sorted(item["rank"] for item in ordered) != list(
                    range(1, metadata["candidate_count"] + 1)
                ):
                    raise DemoDataError(
                        f"Thứ hạng {model} không hợp lệ tại impression {impression_id}."
                    )
                model_rankings[model] = ordered
            result[impression_id] = model_rankings
        return result

    def _read_history(self) -> dict[int, dict[str, list[dict[str, Any]]]]:
        path = self.out_dir / "demo_history.csv"
        rows = self._rows(
            path, {"impression_id", "source", "news_id", "title", "timestamp"}
        )
        history: dict[int, dict[str, list[dict[str, Any]]]] = defaultdict(
            lambda: {"history": [], "observed_clicks": []}
        )
        for raw in rows:
            try:
                impression_id = int(raw["impression_id"])
                timestamp = int(raw["timestamp"]) if raw["timestamp"] else None
            except (TypeError, ValueError) as exc:
                raise DemoDataError(f"Lịch sử đọc không hợp lệ: {raw}") from exc
            if impression_id not in self.impressions:
                continue
            if raw["source"] not in {"History", "observed_click"}:
                raise DemoDataError(f"Nguồn lịch sử không hợp lệ: {raw['source']}")
            if raw["source"] == "observed_click":
                if timestamp is None or timestamp >= self.impressions[impression_id]["timestamp"]:
                    raise DemoDataError(
                        f"Cạnh đồ thị không xảy ra trước impression {impression_id}."
                    )
                target = "observed_clicks"
            else:
                if timestamp is not None:
                    raise DemoDataError("Dòng History không được có timestamp riêng.")
                target = "history"
            history[impression_id][target].append(
                {
                    "news_id": raw["news_id"],
                    "title": raw["title"],
                    "timestamp": timestamp,
                }
            )
        for groups in history.values():
            groups["observed_clicks"].sort(
                key=lambda entry: entry["timestamp"], reverse=True
            )
        return history

    def _read_articles(self) -> dict[str, dict[str, str]]:
        path = self.out_dir / "articles.csv"
        rows = self._rows(path, {"news_id", "title", "category"})
        return {
            row["news_id"]: {
                "title": row["title"],
                "category": row["category"],
            }
            for row in rows
            if row["news_id"]
        }

    def _read_metrics(self) -> list[dict[str, Any]]:
        path = self.out_dir / "metrics_by_seed.csv"
        rows = self._rows(path, {"model", "seed", *METRICS})
        grouped: dict[str, list[dict[str, float]]] = defaultdict(list)
        for raw in rows:
            model = raw["model"]
            if model not in self.models:
                continue
            try:
                grouped[model].append(
                    {metric: float(raw[metric]) for metric in METRICS}
                )
            except (TypeError, ValueError) as exc:
                raise DemoDataError(f"Metric không hợp lệ cho {model}.") from exc
        result = []
        for model in self.models:
            values = grouped.get(model, [])
            if not values:
                continue
            result.append(
                {
                    "model": model,
                    "metrics": {
                        metric: float(np.mean([row[metric] for row in values]))
                        for metric in METRICS
                    },
                    "seeds": len(values),
                }
            )
        return result

    def _read_config(self) -> dict[str, Any]:
        path = self.out_dir / "config.json"
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise DemoDataError(f"Không đọc được cấu hình: {exc}") from exc

    def scenarios(self) -> list[dict[str, Any]]:
        return [
            {
                key: value
                for key, value in item.items()
                if key != "row"
            }
            for item in sorted(
                self.impressions.values(), key=lambda value: value["timestamp"]
            )
        ]

    def scenario(self, impression_id: int) -> dict[str, Any]:
        metadata = self._get_impression(impression_id)
        base_model = self.models[0]
        entries = self.rankings[impression_id][base_model]
        clicked_by_index = {
            entry["index"]: entry["clicked"] for entry in entries
        }
        items = []
        for entry in entries:
            article = self.articles.get(
                entry["news_id"], {"title": entry["news_id"], "category": "khác"}
            )
            items.append(
                {
                    "index": entry["index"],
                    "news_id": entry["news_id"],
                    **article,
                    "clicked": clicked_by_index[entry["index"]],
                }
            )
        histories = self.history.get(
            impression_id, {"history": [], "observed_clicks": []}
        )
        return {
            **metadata,
            "items": items,
            "history": histories,
            "models": self.models,
            "cold_start": metadata["history_count"] == 0,
        }

    def recommendations(
        self,
        impression_id: int,
        models: list[str],
        simulated_history: list[str],
    ) -> dict[str, Any]:
        metadata = self._get_impression(impression_id)
        if not models or len(models) > 3 or len(set(models)) != len(models):
            raise DemoDataError("Chọn từ 1 đến 3 mô hình khác nhau.")
        missing = [model for model in models if model not in self.models]
        if missing:
            raise DemoDataError("Mô hình không khả dụng: " + ", ".join(missing))
        if len(simulated_history) > self.namespace["CFG"].history_size:
            raise DemoDataError(
                f"Lịch sử giả lập tối đa {self.namespace['CFG'].history_size} bài."
            )
        row = metadata["row"]
        base_history = [
            self.namespace["news_ids"][int(news_id)]
            for news_id in self.namespace["dev_log"].hist(row)
        ]
        history_limit = self.namespace["CFG"].history_size
        combined_history = (base_history + simulated_history)[-history_limit:]
        unsupported = (
            [model for model in models if model in ID_EMBEDDING_MODELS]
            if not metadata["train_user"]
            else []
        )

        results = []
        for model in models:
            if model in unsupported:
                results.append(
                    {
                        "model": model,
                        "recommendations": [],
                        "warning": (
                            "Người dùng chưa xuất hiện trong train; mô hình ID "
                            "embedding không thể suy luận cho người dùng này."
                        ),
                    }
                )
                continue
            if simulated_history:
                scores = self.engine.score_with_history(model, row, combined_history)
                base_entries = self.rankings[impression_id][model]
                order = np.argsort(-scores, kind="stable")
                ranks = np.empty(len(order), dtype=np.int32)
                ranks[order] = np.arange(1, len(order) + 1)
                entries = [
                    {
                        **base_entries[index],
                        "score": float(scores[index]),
                        "rank": int(ranks[index]),
                    }
                    for index in range(len(base_entries))
                ]
            else:
                entries = self.rankings[impression_id][model]
            top = sorted(entries, key=lambda entry: entry["rank"])[:10]
            enriched = []
            for entry in top:
                article = self.articles.get(
                    entry["news_id"],
                    {"title": entry["news_id"], "category": "khác"},
                )
                enriched.append(
                    {
                        **entry,
                        **article,
                        "reason": self._reason(entry["news_id"], combined_history),
                    }
                )
            results.append({"model": model, "recommendations": enriched})
        return {
            "impression_id": impression_id,
            "models": results,
            "dynamic": bool(simulated_history),
            "warning": (
                (
                    "Người dùng chưa xuất hiện trong train; không có dự đoán cho "
                    "mô hình ID embedding: " + ", ".join(unsupported) + ". "
                )
                if unsupported
                else ""
            )
            + (
                "Các tin đã bấm được thêm vào hồ sơ nội dung. Cạnh đồ thị của mô hình "
                "vẫn chỉ dùng sự kiện có timestamp trước impression."
                if simulated_history
                else ""
            ),
        }

    def analytics(
        self,
        impression_id: int,
        selected_models: list[str],
        simulated_history: list[str] | None = None,
    ) -> dict[str, Any]:
        metadata = self._get_impression(impression_id)
        simulated_history = simulated_history or []
        if len(simulated_history) > self.namespace["CFG"].history_size:
            raise DemoDataError(
                f"Lịch sử giả lập tối đa {self.namespace['CFG'].history_size} bài."
            )
        unknown = [
            news_id
            for news_id in simulated_history
            if news_id not in self.namespace["news_to_idx"]
        ]
        if unknown:
            raise DemoDataError(f"Không tìm thấy mã bài: {unknown[0]}")
        models = [model for model in selected_models if model in self.models]
        actual_click_ranks = {}
        category_rows = []
        top_sets = {}
        for model in self.models:
            entries = self.rankings[impression_id][model]
            clicked_ranks = sorted(
                entry["rank"] for entry in entries if entry["clicked"]
            )
            if not metadata["train_user"] and model in ID_EMBEDDING_MODELS:
                actual_click_ranks[model] = None
                continue
            actual_click_ranks[model] = clicked_ranks
            top = sorted(entries, key=lambda entry: entry["rank"])[:10]
            top_sets[model] = {entry["news_id"] for entry in top}
            counts = Counter(
                self.articles.get(entry["news_id"], {}).get("category", "khác")
                for entry in top
            )
            category_rows.append(
                {
                    "model": model,
                    "top10": dict(counts),
                    "diversity": len(counts),
                }
            )
        pairs = []
        supported_models = [model for model in models if model in top_sets]
        for index, first in enumerate(supported_models):
            for second in supported_models[index + 1 :]:
                union = top_sets[first] | top_sets[second]
                overlap = (
                    len(top_sets[first] & top_sets[second]) / len(union)
                    if union
                    else 0.0
                )
                pairs.append(
                    {"models": [first, second], "jaccard_top10": overlap}
                )
        history = self.history.get(
            impression_id, {"history": [], "observed_clicks": []}
        )
        history_categories = Counter(
            self.articles.get(item["news_id"], {}).get("category", "khác")
            for item in [*history["history"], *history["observed_clicks"]]
        )
        history_categories.update(
            self.articles.get(news_id, {}).get("category", "khác")
            for news_id in simulated_history
        )
        sampled_groups = self._group_metrics()
        hit_rates = self._sample_hit_rates()
        return {
            "impression_id": impression_id,
            "actual_click_ranks": actual_click_ranks,
            "hit_rates": hit_rates,
            "history_categories": dict(history_categories),
            "recommendation_categories": category_rows,
            "top10_overlap": pairs,
            "history_length": metadata["history_count"],
            "cold_start_comparison": sampled_groups,
            "models": self.models,
        }

    def _sample_hit_rates(self) -> list[dict[str, Any]]:
        result = []
        total = len(self.impressions)
        for model in self.models:
            rates = {}
            for cutoff in (1, 3, 5, 10):
                hits = 0
                for impression_id in self.impressions:
                    entries = self.rankings[impression_id][model]
                    hits += int(
                        any(
                            entry["clicked"] and entry["rank"] <= cutoff
                            for entry in entries
                        )
                    )
                rates[f"hit@{cutoff}"] = hits / total if total else 0.0
            result.append({"model": model, "impressions": total, **rates})
        return result

    def _group_metrics(self) -> dict[str, Any]:
        cold = [
            item
            for item in self.impressions.values()
            if item["history_count"] == 0
        ]
        long = [
            item
            for item in self.impressions.values()
            if item["history_count"] >= 10
        ]
        return {
            "definition": "cold-start: History rỗng; History dài: từ 10 bài",
            "cold_start": self._aggregate_group(cold),
            "long_history": self._aggregate_group(long),
        }

    def _aggregate_group(self, impressions: list[dict[str, Any]]) -> list[dict[str, Any]]:
        result = []
        for model in self.models:
            values: dict[str, list[float]] = {metric: [] for metric in METRICS}
            for metadata in impressions:
                entries = self.rankings[metadata["id"]][model]
                scores = np.asarray([entry["score"] for entry in entries])
                labels = np.asarray([entry["clicked"] for entry in entries], dtype=int)
                metrics = self._impression_metrics(labels, scores)
                for metric, value in metrics.items():
                    if math.isfinite(value):
                        values[metric].append(value)
            result.append(
                {
                    "model": model,
                    "impressions": len(impressions),
                    "metrics": {
                        metric: (
                            float(np.mean(scores)) if scores else None
                        )
                        for metric, scores in values.items()
                    },
                }
            )
        return result

    @staticmethod
    def _impression_metrics(labels: np.ndarray, scores: np.ndarray) -> dict[str, float]:
        positives = int(labels.sum())
        negatives = len(labels) - positives
        if not positives or not negatives:
            return {metric: math.nan for metric in METRICS}
        from scipy.stats import rankdata

        order = np.argsort(-scores, kind="stable")
        ranked = labels[order]
        auc = (
            rankdata(scores)[labels == 1].sum() - positives * (positives + 1) / 2
        ) / (positives * negatives)
        reciprocal = float(
            (ranked / np.arange(1, len(ranked) + 1)).sum() / positives
        )
        result = {"AUC": float(auc), "MRR": reciprocal}
        for cutoff in (5, 10):
            size = min(cutoff, len(labels))
            discounts = 1 / np.log2(np.arange(size) + 2)
            ideal = np.sort(labels)[::-1][:size] @ discounts
            result[f"nDCG@{cutoff}"] = (
                float(ranked[:size] @ discounts / ideal) if ideal else math.nan
            )
        result["Recall@10"] = float(ranked[:10].sum() / positives)
        return result

    def _reason(self, news_id: str, history_ids: list[str]) -> dict[str, Any] | None:
        if not history_ids:
            return None
        indices = self.namespace["news_to_idx"]
        valid = [item for item in history_ids if item in indices]
        if not valid or news_id not in indices:
            return None
        features = self.namespace["news_features"]
        candidate = np.asarray(features[indices[news_id]], dtype=np.float64)
        history = np.asarray(
            [features[indices[item]] for item in valid], dtype=np.float64
        )
        candidate_norm = np.linalg.norm(candidate)
        norms = np.linalg.norm(history, axis=1)
        similarities = history @ candidate / np.maximum(norms * candidate_norm, 1e-12)
        best = int(np.argmax(similarities))
        title = self.namespace["news_titles"][indices[valid[best]]]
        return {"title": title, "similarity": float(similarities[best])}

    def _get_impression(self, impression_id: int) -> dict[str, Any]:
        try:
            return self.impressions[impression_id]
        except KeyError as exc:
            raise KeyError(f"Không tìm thấy impression {impression_id}.") from exc
