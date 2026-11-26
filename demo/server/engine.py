from __future__ import annotations

import json
import os
import re
import sys
import types
from dataclasses import fields
from pathlib import Path
from typing import Any

import numpy as np
from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_ORDER = (
    "TGAT_PLM",
    "TGAT",
    "NPA",
    "NRMS",
    "LSTUR",
    "NAML",
    "LightGCN",
    "TCCM_MIND",
    "Content",
    "RecentPopularity",
)


class EngineError(RuntimeError):
    """Raised when the notebook runtime cannot be initialized."""


class Engine:
    """Loads notebook inference helpers and the available trained checkpoints once."""

    def __init__(
        self,
        data_root: Path | None = None,
        out_dir: Path | None = None,
        notebook_path: Path | None = None,
        device: str | None = None,
    ) -> None:
        load_dotenv(PROJECT_ROOT / ".env")
        self.data_root = Path(
            data_root or os.environ.get("MIND_DATA_ROOT", PROJECT_ROOT)
        ).resolve()
        self.out_dir = Path(
            out_dir
            or os.environ.get(
                "MIND_OUT",
                PROJECT_ROOT / "results" / "mind_tgat_v2_full" / "20261123_163008_38d838",
            )
        ).resolve()
        self.notebook_path = Path(
            notebook_path
            or os.environ.get("MIND_NOTEBOOK", PROJECT_ROOT / "notebook2559423379.ipynb")
        ).resolve()
        self.device_name = device or os.environ.get("MIND_DEVICE", "cpu")
        self._namespace = self._initialize_notebook()
        self.seed = int(self._namespace["CFG"].seeds[0])
        self.models: dict[str, Any] = {}
        self.model_errors: dict[str, str] = {}
        for name in MODEL_ORDER:
            if name in {"Content", "RecentPopularity"}:
                self.models[name] = name
                continue
            checkpoint = self.out_dir / f"{name}_seed{self.seed}.pt"
            if not checkpoint.is_file():
                continue
            try:
                self.models[name] = self.load_ranker(name, self.seed)
            except Exception as exc:
                self.model_errors[name] = str(exc)
                raise EngineError(f"Không nạp được mô hình {name}: {exc}") from exc

    @property
    def model_names(self) -> list[str]:
        return [name for name in MODEL_ORDER if name in self.models]

    @property
    def namespace(self) -> dict[str, Any]:
        return self._namespace

    def score_impression(self, model: str, log: Any, row: int):
        if model not in self.models:
            raise KeyError(f"Mô hình không khả dụng: {model}")
        return self._namespace["score_impression"](self.models[model], log, row)

    def load_ranker(self, name: str, seed: int | None = None):
        if name not in MODEL_ORDER:
            raise KeyError(f"Mô hình không được hỗ trợ: {name}")
        model_seed = self.seed if seed is None else seed
        checkpoint = self.out_dir / f"{name}_seed{model_seed}.pt"
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Không tìm thấy checkpoint: {checkpoint}")
        return self._namespace["load_ranker"](name, model_seed)

    def score_with_history(
        self, model: str, row: int, history_news_ids: list[str]
    ) -> np.ndarray:
        if model not in self.models:
            raise KeyError(f"Mô hình không khả dụng: {model}")
        namespace = self._namespace
        log = namespace["dev_log"]
        row = int(row)
        if len(history_news_ids) > namespace["CFG"].history_size:
            raise ValueError(
                f"Lịch sử vượt quá {namespace['CFG'].history_size} bài."
            )
        try:
            history = np.asarray(
                [namespace["news_to_idx"][news_id] for news_id in history_news_ids],
                dtype=np.int32,
            )
        except KeyError as exc:
            raise ValueError(f"Không tìm thấy mã bài: {exc.args[0]}") from exc

        class ImpressionContext:
            split = f"simulation-{int(log.iid[row])}-{hash(tuple(history_news_ids))}"

            def __init__(self) -> None:
                self.user = log.user[row : row + 1]
                self.ts = log.ts[row : row + 1]
                self.history = history
                self.hptr = np.asarray([0, len(history)], dtype=np.int64)
                self.candidates, self.labels = log.cand(row)
                self.cptr = np.asarray(
                    [0, len(self.candidates)], dtype=np.int64
                )

            def hist(self, context_row: int) -> np.ndarray:
                if context_row != 0:
                    raise IndexError(context_row)
                return self.history

            def cand(self, context_row: int):
                if context_row != 0:
                    raise IndexError(context_row)
                return self.candidates, self.labels

        context = ImpressionContext()
        return np.asarray(
            self.score_impression(model, context, 0), dtype=np.float64
        )

    def _initialize_notebook(self) -> dict[str, Any]:
        if not self.notebook_path.is_file():
            raise EngineError(f"Không tìm thấy notebook: {self.notebook_path}")
        config_path = self.out_dir / "config.json"
        if not config_path.is_file():
            raise EngineError(f"Không tìm thấy config.json: {config_path}")
        if not self.data_root.is_dir():
            raise EngineError(f"Không tìm thấy thư mục dữ liệu: {self.data_root}")

        config_content = config_path.read_text(encoding="utf-8")
        saved_config = json.loads(config_content)
        notebook = json.loads(self.notebook_path.read_text(encoding="utf-8"))
        cells = notebook.get("cells", [])
        runtime_module = types.ModuleType(f"_mind_notebook_runtime_{id(self)}")
        runtime_module.__file__ = str(self.notebook_path)
        sys.modules[runtime_module.__name__] = runtime_module
        self._runtime_module = runtime_module
        namespace = runtime_module.__dict__
        source = self._cell_source(cells, 1)
        source = re.sub(
            r'^DATA_ROOT = .*$',
            'DATA_ROOT = os.environ["MIND_DATA_ROOT"]',
            source,
            flags=re.MULTILINE,
        )
        source = re.sub(
            r'^OUTPUT_BASE = .*$',
            'OUTPUT_BASE = str(Path(os.environ["MIND_OUT"]).parent)',
            source,
            flags=re.MULTILINE,
        )
        source = re.sub(
            r'^RUN_ID = .*$',
            'RUN_ID = Path(os.environ["MIND_OUT"]).name',
            source,
            flags=re.MULTILINE,
        )
        source = re.sub(
            r'^OUT = .*$',
            'OUT = Path(os.environ["MIND_OUT"])',
            source,
            flags=re.MULTILINE,
        )
        source = re.sub(
            r'^DEVICE = .*$',
            'DEVICE = torch.device(os.environ.get("MIND_DEVICE", "cpu"))',
            source,
            flags=re.MULTILINE,
        )
        source = re.sub(
            r'^\(OUT / "(?:config|environment)\.json"\)\..*$',
            "",
            source,
            flags=re.MULTILINE,
        )
        old_data_root = os.environ.get("MIND_DATA_ROOT")
        old_out = os.environ.get("MIND_OUT")
        old_device = os.environ.get("MIND_DEVICE")
        os.environ["MIND_DATA_ROOT"] = str(self.data_root)
        os.environ["MIND_OUT"] = str(self.out_dir)
        os.environ["MIND_DEVICE"] = self.device_name
        try:
            exec(compile(source, f"{self.notebook_path}#cell-1", "exec"), namespace)
            config = saved_config
            settings_fields = {field.name for field in fields(namespace["Settings"])}
            settings = {
                key: value for key, value in config.items() if key in settings_fields
            }
            settings["seeds"] = tuple(settings.get("seeds", (settings["seed"],)))
            settings["models"] = tuple(settings["models"])
            namespace["CFG"] = namespace["Settings"](**settings)
            namespace["DEVICE"] = namespace["torch"].device(self.device_name)
            namespace["OUT"] = self.out_dir
            namespace["DATA_ROOT"] = self.data_root
            namespace["USE_PLM"] = any("PLM" in model for model in settings["models"])

            # Run notebook data/model definitions only; skip training and feature encoding.
            self._exec_cell(namespace, cells, 3)
            self._exec_cell(namespace, cells, 7)
            self._load_features(namespace)
            self._exec_cell_prefix(namespace, cells, 13, "def audit_causality")
            self._exec_profile_helpers(namespace, cells, 16)
            for index in (18, 20, 23):
                self._exec_cell(namespace, cells, index)
            self._install_compatible_loader(namespace, cells)
        except Exception as exc:
            raise EngineError(f"Không khởi tạo được Engine từ notebook: {exc}") from exc
        finally:
            if old_data_root is None:
                os.environ.pop("MIND_DATA_ROOT", None)
            else:
                os.environ["MIND_DATA_ROOT"] = old_data_root
            if old_out is None:
                os.environ.pop("MIND_OUT", None)
            else:
                os.environ["MIND_OUT"] = old_out
            if old_device is None:
                os.environ.pop("MIND_DEVICE", None)
            else:
                os.environ["MIND_DEVICE"] = old_device
        return namespace

    @staticmethod
    def _cell_source(cells: list[dict[str, Any]], index: int) -> str:
        try:
            cell = cells[index]
        except IndexError as exc:
            raise EngineError(f"Notebook thiếu cell {index}.") from exc
        if cell.get("cell_type") != "code":
            raise EngineError(f"Cell {index} của notebook không phải code.")
        return "".join(cell.get("source", []))

    def _exec_cell(
        self, namespace: dict[str, Any], cells: list[dict[str, Any]], index: int
    ) -> None:
        source = self._cell_source(cells, index)
        exec(compile(source, f"{self.notebook_path}#cell-{index}", "exec"), namespace)

    def _exec_cell_prefix(
        self,
        namespace: dict[str, Any],
        cells: list[dict[str, Any]],
        index: int,
        stop_before: str,
    ) -> None:
        source = self._cell_source(cells, index)
        if stop_before not in source:
            raise EngineError(f"Không tìm thấy mốc {stop_before!r} trong cell {index}.")
        source = source.split(stop_before, 1)[0]
        exec(compile(source, f"{self.notebook_path}#cell-{index}", "exec"), namespace)

    def _load_features(self, namespace: dict[str, Any]) -> None:
        train_log, dev_log = namespace["train_log"], namespace["dev_log"]
        fit_rows = namespace["fit_rows"]
        n_news = namespace["N_NEWS"]
        fit_mask = namespace["np"].zeros(n_news + 1, dtype=bool)
        for row in fit_rows:
            fit_mask[train_log.hist(row)] = True
            fit_mask[train_log.cand(row)[0]] = True
        fit_mask[0] = False
        active_mask = fit_mask.copy()
        for log in (train_log, dev_log):
            active_mask[log.history] = True
            active_mask[log.candidates] = True
        active_mask[0] = False
        namespace["fit_news_mask"] = fit_mask
        namespace["fit_news"] = namespace["np"].flatnonzero(fit_mask)
        namespace["active_news"] = namespace["np"].flatnonzero(active_mask)

        tfidf_path = self.out_dir / "news_features.npy"
        plm_path = self.out_dir / "news_features_plm.npy"
        if not tfidf_path.is_file():
            raise EngineError(f"Thiếu đặc trưng nội dung: {tfidf_path}")
        namespace["news_features"] = namespace["np"].load(tfidf_path)
        namespace["news_features_plm"] = (
            namespace["np"].load(plm_path) if plm_path.is_file() else None
        )
        if namespace["USE_PLM"] and namespace["news_features_plm"] is None:
            raise EngineError(f"Thiếu đặc trưng PLM: {plm_path}")

    def _exec_profile_helpers(
        self, namespace: dict[str, Any], cells: list[dict[str, Any]], index: int
    ) -> None:
        source = self._cell_source(cells, index)
        marker = "if CFG.profile_cache:"
        if marker not in source:
            raise EngineError(f"Cell {index} không có cấu hình history profile cache.")
        feature_keys = ["tfidf"] + (["plm"] if namespace["USE_PLM"] else [])
        cache_paths = {
            (key, log.split): self.out_dir
            / f"history_profile_{key}_{log.split}.npy"
            for key in feature_keys
            for log in (namespace["train_log"], namespace["dev_log"])
        }
        if all(path.is_file() for path in cache_paths.values()):
            source = source.replace(marker, "if False:", 1)
            exec(
                compile(source, f"{self.notebook_path}#cell-{index}", "exec"),
                namespace,
            )
            for (key, split), path in cache_paths.items():
                log = namespace[f"{split}_log"]
                profile = namespace["np"].load(path, mmap_mode="r")
                if profile.shape[0] != len(log):
                    raise EngineError(f"History profile không khớp: {path.name}")
                namespace["PROFILE_CACHE"][(id(log), key)] = profile
        else:
            exec(compile(source, f"{self.notebook_path}#cell-{index}", "exec"), namespace)

    def _install_compatible_loader(
        self, namespace: dict[str, Any], cells: list[dict[str, Any]]
    ) -> None:
        import ast

        source = self._cell_source(cells, 28)
        tree = ast.parse(source)
        loader_nodes = [
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "load_ranker"
            or isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name) and target.id == "DEMO_MODEL"
                for target in node.targets
            )
        ]
        if not any(
            isinstance(node, ast.FunctionDef) and node.name == "load_ranker"
            for node in loader_nodes
        ):
            raise EngineError("Notebook cell 28 thiếu hàm load_ranker.")
        module = ast.fix_missing_locations(ast.Module(body=loader_nodes, type_ignores=[]))
        exec(
            compile(module, f"{self.notebook_path}#cell-28", "exec"),
            namespace,
        )
        notebook_loader = namespace["load_ranker"]

        def load_ranker(name: str | None = None, seed: int | None = None):
            actual_name = namespace["DEMO_MODEL"] if name is None else name
            actual_seed = namespace["CFG"].seeds[0] if seed is None else seed
            checkpoint_path = namespace["OUT"] / f"{actual_name}_seed{actual_seed}.pt"
            if actual_name.startswith("TGAT"):
                return notebook_loader(actual_name, actual_seed)
            model = namespace["build_model"](actual_name).to(namespace["DEVICE"])
            checkpoint = namespace["torch"].load(
                checkpoint_path,
                map_location=namespace["DEVICE"],
                weights_only=False,
            )
            model.load_state_dict(checkpoint["model_state"])
            model.eval()
            return model

        namespace["load_ranker"] = load_ranker
