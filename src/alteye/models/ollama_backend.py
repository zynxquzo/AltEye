"""Ollama로 서빙되는 로컬 GGUF VLM을 백엔드로 쓰는 판정기.

04_model_selection.md에서 확정한 Qwen2.5-VL-7B-Instruct(`configs/model.yaml`
`ollama_model_name: alteye-qwen25vl`)를 기본 대상으로 하되, `model_name`을
바꿔 끼우면 Ollama에 등록된 다른 VLM(예: 파인튜닝 전 원본 `qwen2.5vl:7b`)도
동일 인터페이스로 평가할 수 있다.

VARCO-VISION-2.0 계열은 이 백엔드로 못 쓴다 — Ollama 공식 라이브러리에
GGUF가 없다(`ollama.com/search?q=varco` 확인, 2026-09-20). 대신
`alteye.models.hf_backend.HFVLMJudge`(transformers 직접 로드)를 쓴다.
"""

from __future__ import annotations

from pathlib import Path

import ollama

from alteye.consistency.base import ConsistencyJudge, JudgeResult
from alteye.consistency.parsing import parse_judge_response
from alteye.consistency.prompts import build_user_prompt, load_system_instructions
from alteye.data.schema import KoAltQRecord
from alteye.preprocessing.image_io import resolve_processed_image_path


class OllamaVLMJudge(ConsistencyJudge):
    def __init__(
        self,
        model_name: str,
        host: str = "http://localhost:11434",
        images_dir: Path | str | None = None,
        raw_images_dir: Path | str | None = None,
        include_context: bool = True,
        temperature: float = 0.0,
    ):
        self.model_name = model_name
        self.host = host
        self.images_dir = Path(images_dir) if images_dir else None
        self.raw_images_dir = Path(raw_images_dir) if raw_images_dir else None
        self.include_context = include_context
        self.temperature = temperature
        self._client = ollama.Client(host=host)
        self._system_instructions = load_system_instructions()

    def _resolve_image(self, record: KoAltQRecord) -> Path:
        if self.images_dir is not None:
            resolved = resolve_processed_image_path(record.record_id, self.images_dir)
            if resolved is not None:
                return resolved
        if self.raw_images_dir is not None and record.image_file:
            fallback = record.resolve_image_path(self.raw_images_dir)
            if fallback is not None and fallback.exists():
                return fallback
        raise FileNotFoundError(
            f"{record.record_id}: 전처리된 이미지도 원본 이미지도 찾을 수 없음 "
            f"(images_dir={self.images_dir}, raw_images_dir={self.raw_images_dir})"
        )

    def judge(self, record: KoAltQRecord, role) -> JudgeResult:
        image_path = self._resolve_image(record)
        user_prompt = build_user_prompt(record, role, include_context=self.include_context)

        response = self._client.chat(
            model=self.model_name,
            messages=[
                {"role": "system", "content": self._system_instructions},
                {"role": "user", "content": user_prompt, "images": [str(image_path)]},
            ],
            format="json",
            options={"temperature": self.temperature},
        )
        content = response["message"]["content"]
        return parse_judge_response(content)
