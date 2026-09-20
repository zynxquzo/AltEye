"""transformers로 직접 로드하는 VLM 백엔드.

VARCO-VISION-2.0 계열을 위해 추가했다 — Ollama 공식 라이브러리에 GGUF가
없어(`ollama.com/search?q=varco`, 2026-09-20 확인) OllamaVLMJudge를 쓸 수
없다. safetensors로 배포되는 HF 모델이면 Qwen2.5-VL 등 다른 후보에도
동일 인터페이스로 쓸 수 있다.

**실행 위치**: 05_experiments.md 실측(2026-09-20) — 로컬 CPU 환경에서
Qwen2.5-VL-7B 전체 컨텍스트 프롬프트 1건 처리에 353.6초가 걸렸다(모델
로드 제외). 520건 전체면 수십 시간이 걸려 비현실적이라고 판단, 실제
대량 평가(exp_00/exp_01)는 `notebooks/01_zeroshot_baseline.ipynb`로
Colab/Kaggle GPU에서 돌린다. 로컬 CPU는 소규모 스모크 테스트로 파이프라인
동작만 검증하는 용도로 한정한다. `device="cuda"`, `load_in_4bit=True`
조합이 GPU(T4) 실행 기본값이다.
"""

from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

from alteye.consistency.base import ConsistencyJudge, JudgeResult
from alteye.consistency.parsing import parse_judge_response
from alteye.consistency.prompts import build_user_prompt, load_system_instructions
from alteye.data.schema import KoAltQRecord
from alteye.preprocessing.image_io import resolve_processed_image_path


class HFVLMJudge(ConsistencyJudge):
    def __init__(
        self,
        model_name: str,
        images_dir: Path | str | None = None,
        raw_images_dir: Path | str | None = None,
        include_context: bool = True,
        device: str = "cpu",
        dtype: torch.dtype = torch.float32,
        max_new_tokens: int = 200,
        load_in_4bit: bool = False,
    ):
        self.model_name = model_name
        self.images_dir = Path(images_dir) if images_dir else None
        self.raw_images_dir = Path(raw_images_dir) if raw_images_dir else None
        self.include_context = include_context
        self.device = device
        self.max_new_tokens = max_new_tokens
        self._system_instructions = load_system_instructions()

        self._processor = AutoProcessor.from_pretrained(model_name)
        quantization_config = (
            BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=dtype,
                bnb_4bit_quant_type="nf4",
            )
            if load_in_4bit
            else None
        )
        self._model = AutoModelForImageTextToText.from_pretrained(
            model_name,
            torch_dtype=dtype,
            quantization_config=quantization_config,
            device_map=device if load_in_4bit else None,
        )
        if not load_in_4bit:
            self._model = self._model.to(device)
        self._model.eval()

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
        image = Image.open(image_path).convert("RGB")
        user_prompt = build_user_prompt(record, role, include_context=self.include_context)

        messages = [
            {"role": "system", "content": [{"type": "text", "text": self._system_instructions}]},
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": user_prompt},
                ],
            },
        ]
        prompt_text = self._processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = self._processor(images=image, text=prompt_text, return_tensors="pt").to(
            self.device
        )

        with torch.no_grad():
            output_ids = self._model.generate(
                **inputs, max_new_tokens=self.max_new_tokens, do_sample=False
            )
        generated = output_ids[:, inputs["input_ids"].shape[1] :]
        text = self._processor.batch_decode(generated, skip_special_tokens=True)[0]
        return parse_judge_response(text)
