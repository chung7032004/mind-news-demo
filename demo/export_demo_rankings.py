from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

if __package__:
    from .server.engine import Engine
else:
    from server.engine import Engine


def export(engine: Engine, limit: int, seed: int) -> tuple[int, int]:
    namespace = engine.namespace
    log = namespace["dev_log"]
    rows = np.asarray(namespace["holdout_rows"], dtype=np.int64)
    if limit < 1:
        raise ValueError("--limit phải lớn hơn 0.")
    if limit < len(rows):
        rng = np.random.default_rng(seed)
        rows = np.sort(rng.choice(rows, size=limit, replace=False))
    else:
        rows = np.sort(rows)

    users_in_train = np.zeros(namespace["N_USERS"] + 1, dtype=bool)
    fit_rows = namespace["fit_rows"]
    users_in_train[np.unique(namespace["train_log"].user[fit_rows])] = True
    impression_path = engine.out_dir / "demo_impressions.csv"
    rankings_path = engine.out_dir / "demo_rankings.csv"
    history_path = engine.out_dir / "demo_history.csv"

    with (
        impression_path.open("w", encoding="utf-8", newline="") as impressions_file,
        rankings_path.open("w", encoding="utf-8", newline="") as rankings_file,
        history_path.open("w", encoding="utf-8", newline="") as history_file,
    ):
        impression_writer = csv.DictWriter(
            impressions_file,
            fieldnames=(
                "impression_id",
                "row",
                "user_id",
                "timestamp",
                "candidate_count",
                "history_count",
                "train_user",
            ),
        )
        ranking_writer = csv.DictWriter(
            rankings_file,
            fieldnames=(
                "impression_id",
                "candidate_index",
                "news_id",
                "model",
                "score",
                "rank",
                "clicked",
            ),
        )
        history_writer = csv.DictWriter(
            history_file,
            fieldnames=(
                "impression_id",
                "source",
                "news_id",
                "title",
                "timestamp",
            ),
        )
        impression_writer.writeheader()
        ranking_writer.writeheader()
        history_writer.writeheader()

        for row_value in rows:
            row = int(row_value)
            impression_id = int(log.iid[row])
            user_index = int(log.user[row])
            timestamp = int(log.ts[row])
            candidates, labels = log.cand(row)
            history = log.hist(row)
            impression_writer.writerow(
                {
                    "impression_id": impression_id,
                    "row": row,
                    "user_id": namespace["user_ids"][user_index],
                    "timestamp": timestamp,
                    "candidate_count": len(candidates),
                    "history_count": len(history),
                    "train_user": int(users_in_train[user_index]),
                }
            )
            for history_id in history:
                history_writer.writerow(
                    {
                        "impression_id": impression_id,
                        "source": "History",
                        "news_id": namespace["news_ids"][int(history_id)],
                        "title": namespace["news_titles"][int(history_id)],
                        "timestamp": "",
                    }
                )
            graph_nodes, graph_times, graph_mask = namespace["graph"].sample(
                [namespace["N_NEWS"] + user_index],
                [timestamp],
                namespace["CFG"].history_size,
            )
            for news_index, event_time in zip(
                graph_nodes[0][graph_mask[0]], graph_times[0][graph_mask[0]]
            ):
                if int(event_time) >= timestamp:
                    raise RuntimeError(
                        f"Graph có cạnh không quá khứ trong impression {impression_id}."
                    )
                history_writer.writerow(
                    {
                        "impression_id": impression_id,
                        "source": "observed_click",
                        "news_id": namespace["news_ids"][int(news_index)],
                        "title": namespace["news_titles"][int(news_index)],
                        "timestamp": int(event_time),
                    }
                )

            for model_name in engine.model_names:
                scores = np.asarray(
                    engine.score_impression(model_name, log, row), dtype=np.float64
                )
                if len(scores) != len(candidates) or not np.isfinite(scores).all():
                    raise ValueError(
                        f"Điểm {model_name} không hợp lệ tại impression {impression_id}."
                    )
                order = np.argsort(-scores, kind="stable")
                ranks = np.empty(len(order), dtype=np.int32)
                ranks[order] = np.arange(1, len(order) + 1)
                for index, (news_index, score, rank, clicked) in enumerate(
                    zip(candidates, scores, ranks, labels)
                ):
                    ranking_writer.writerow(
                        {
                            "impression_id": impression_id,
                            "candidate_index": index,
                            "news_id": namespace["news_ids"][int(news_index)],
                            "model": model_name,
                            "score": float(score),
                            "rank": int(rank),
                            "clicked": int(clicked),
                        }
                    )

    manifest = {
        "seed": seed,
        "impressions": len(rows),
        "models": engine.model_names,
        "data_root": str(engine.data_root),
        "out_dir": str(engine.out_dir),
    }
    (engine.out_dir / "demo_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return len(rows), sum(
        int(log.cptr[row + 1] - log.cptr[row]) for row in rows
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Chấm điểm impression dev bằng checkpoint có sẵn; không huấn luyện."
    )
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Chỉ khởi tạo Engine và nạp checkpoint để kiểm tra.",
    )
    args = parser.parse_args()
    engine = Engine()
    print("Mô hình đã nạp:", ", ".join(engine.model_names))
    if args.check:
        return 0
    count, candidates = export(engine, args.limit, args.seed)
    print(
        f"Đã ghi {count} impression / {candidates} ứng viên vào "
        f"{engine.out_dir}\\demo_rankings.csv"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
