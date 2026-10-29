"""HTTP API. POST /v1/judge (multipart), GET /health, GET / (데모 페이지)."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

from alteye.service.engine import MAX_IMAGE_BYTES, JudgeEngine, JudgeInput, ServiceError

_DEMO_HTML = Path(__file__).with_name("demo.html")


class JudgeResponse(BaseModel):
    label: str
    binary: str
    rationale: str
    warnings: list[str]
    rules_applied: list[str]
    latency_ms: int
    model: str


class ErrorResponse(BaseModel):
    error: str
    message: str


def create_app(engine: JudgeEngine) -> FastAPI:
    app = FastAPI(title="AltEye", version="0.1.0", description="한국어 alt 텍스트 품질 판정 (7범주)")

    @app.exception_handler(ServiceError)
    async def _service_error(_, exc: ServiceError):
        return JSONResponse(status_code=exc.status, content={"error": exc.code, "message": exc.message})

    @app.get("/health")
    def health():
        return {"status": "ok", "model": engine.model_tag, "rules": list(engine.rules)}

    @app.post(
        "/v1/judge",
        response_model=JudgeResponse,
        responses={413: {"model": ErrorResponse}, 422: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
    )
    def judge(
        image: UploadFile = File(..., description="판정할 이미지 (png/jpg/gif/bmp/webp/svg, 10MB 이하)"),
        alt_text: str = Form("", description="판정할 alt 텍스트. 빈 문자열도 허용(빈 alt 판정)"),
        page_title: str = Form(""),
        context_text: str = Form("", description="이미지 주변 텍스트(500자까지 사용)"),
        in_link: bool = Form(False),
        link_dest: str = Form("", description="링크의 표시 텍스트(링크 URL이 아님)"),
        heading_path: str = Form("", description='" > "로 이은 제목 경로'),
    ):
        data = image.file.read(MAX_IMAGE_BYTES + 1)
        out = engine.judge(
            JudgeInput(
                alt_text=alt_text,
                image_bytes=data,
                page_title=page_title,
                context_text=context_text,
                in_link=in_link,
                link_dest=link_dest,
                heading_path=heading_path,
            )
        )
        return JudgeResponse(
            label=out.label.value,
            binary=out.binary,
            rationale=out.rationale,
            warnings=out.warnings,
            rules_applied=out.rules_applied,
            latency_ms=out.latency_ms,
            model=engine.model_tag,
        )

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def demo():
        return _DEMO_HTML.read_text(encoding="utf-8")

    return app
