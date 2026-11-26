from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .demo_data import DemoData, DemoDataError, MODEL_INFO
from .engine import Engine, EngineError


WEB_ROOT = Path(__file__).resolve().parents[1] / "web"


class RecommendationRequest(BaseModel):
    impression_id: int
    models: list[str] = Field(min_length=1, max_length=3)
    simulated_history: list[str] = Field(default_factory=list, max_length=50)


@asynccontextmanager
async def lifespan(app: FastAPI):
    engine = Engine()
    data = DemoData(engine)
    app.state.engine = engine
    app.state.data = data
    yield


app = FastAPI(title="MIND-small · Gợi ý tin tức", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=WEB_ROOT), name="static")


@app.exception_handler(RequestValidationError)
async def validation_error(
    request: Request, exc: RequestValidationError
) -> Any:
    return JSONResponse(
        status_code=422,
        content={
            "detail": "Dữ liệu gửi lên chưa hợp lệ. Vui lòng kiểm tra lựa chọn và thử lại."
        },
    )


def get_data(request: Request) -> DemoData:
    data = getattr(request.app.state, "data", None)
    if data is None:
        raise HTTPException(
            status_code=503,
            detail="Dịch vụ chưa sẵn sàng. Kiểm tra cấu hình và khởi động lại ứng dụng.",
        )
    return data


def translate_error(exc: Exception) -> HTTPException:
    if isinstance(exc, KeyError):
        return HTTPException(status_code=404, detail=str(exc).strip("'"))
    if isinstance(exc, (DemoDataError, ValueError)):
        return HTTPException(status_code=400, detail=str(exc))
    if isinstance(exc, EngineError):
        return HTTPException(status_code=503, detail=str(exc))
    return HTTPException(status_code=500, detail=f"Đã xảy ra lỗi: {exc}")


@app.get("/", include_in_schema=False)
def home() -> FileResponse:
    return FileResponse(WEB_ROOT / "index.html")


@app.get("/api/health")
def health(request: Request) -> dict[str, Any]:
    data = get_data(request)
    return {"ok": True, "models": data.models, "impressions": len(data.impressions)}


@app.get("/api/bootstrap")
def bootstrap(request: Request) -> dict[str, Any]:
    data = get_data(request)
    categories = sorted(
        {
            item["category"]
            for item in data.articles.values()
            if item["category"]
        }
    )
    return {
        "models": [
            {"id": model, **MODEL_INFO.get(model, {"name": model, "description": ""})}
            for model in data.models
        ],
        "categories": categories,
        "metrics": data.metrics,
        "config": data.config,
        "impression_count": len(data.impressions),
        "seed": data.engine.seed,
    }


@app.get("/api/impressions")
def impressions(request: Request) -> dict[str, Any]:
    data = get_data(request)
    return {"impressions": data.scenarios()}


@app.get("/api/impression/{impression_id}")
def impression(impression_id: int, request: Request) -> dict[str, Any]:
    try:
        return get_data(request).scenario(impression_id)
    except Exception as exc:
        raise translate_error(exc) from exc


@app.post("/api/recommendations")
def recommendations(
    body: RecommendationRequest, request: Request
) -> dict[str, Any]:
    try:
        return get_data(request).recommendations(
            body.impression_id, body.models, body.simulated_history
        )
    except Exception as exc:
        raise translate_error(exc) from exc


@app.get("/api/analysis/{impression_id}")
def analysis(
    impression_id: int,
    request: Request,
    models: str = Query(default=""),
    simulated_history: list[str] | None = Query(default=None),
) -> dict[str, Any]:
    selected = [model for model in models.split(",") if model]
    try:
        return get_data(request).analytics(
            impression_id, selected, simulated_history
        )
    except Exception as exc:
        raise translate_error(exc) from exc


@app.get("/api/export.csv")
def export_csv(request: Request) -> FileResponse:
    data = get_data(request)
    path = data.out_dir / "demo_rankings.csv"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Chưa có tệp ranking để xuất.")
    return FileResponse(
        path,
        media_type="text/csv; charset=utf-8",
        filename="mind_demo_rankings.csv",
    )
