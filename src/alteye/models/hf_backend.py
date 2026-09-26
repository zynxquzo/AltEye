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

**이미지 크기 제한(2026-09-26, Kaggle T4 OOM 대응)**: Qwen2.5-VL은 이미지를
원본 해상도 그대로(28px 단위 반올림) 비전 토큰으로 바꾸고, 기본 상한
`max_pixels`가 12.8MP(약 3584²)라 사실상 제한이 없다. val 2번째 레코드
`r00737652af`(3000×2000, 6.0MP → 비전 토큰 약 7,600개)에서 9.02GiB 할당을
시도하다 T4(14.56GiB)에서 OOM이 났다. 같은 설정으로 1번째 레코드(54×54)는
5.2초에 정상 처리됐다. 그래서 `judge()` 진입 시 긴 변을
`max_image_side`(기본 768, `configs/model.yaml`)로 줄인다. 처리 방식은 다음과 같다.
- 종횡비는 보존하고 확대는 하지 않는다(`Image.thumbnail`). 02_eda.md 3절
  "종횡비 왜곡 금지" 원칙을 따른다. Qwen2.5-VL은 가변 종횡비를 그대로 받으므로
  letterbox 패딩은 넣지 않는다.
- 프로세서의 `min_pixels`/`max_pixels`로 제한하는 방법도 검토했지만 채택하지
  않았다. 이 파라미터는 Qwen2-VL 계열 이미지 프로세서 전용이다. VARCO-VISION
  (LLaVA-OneVision 계열)은 다른 프로세서라 같은 인자가 무시되거나 에러가 난다.
  transformers 버전에 따라 키 이름도 바뀌었다(`max_pixels` → `size["longest_edge"]`).
  PIL 단계에서 줄이면 두 모델에 같은 입력이 들어가서 비교 실험(exp_00)도 공정하다.
"""

from __future__ import annotations

import gc
import sys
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
        max_image_side: int | None = 768,
    ):
        self.model_name = model_name
        self.images_dir = Path(images_dir) if images_dir else None
        self.raw_images_dir = Path(raw_images_dir) if raw_images_dir else None
        self.include_context = include_context
        self.device = device
        # 200이면 JSON({"label", "rationale"} 1문장) 응답에 충분하다. KV 캐시는
        # 토큰당 약 56KB(Qwen2.5-7B: 28층 x KV헤드 4 x 128차원 x K/V x fp16)라
        # 200토큰이어도 약 11MB다. 비전 토큰 수천 개에 비하면 무시할 수준이라
        # OOM 원인이 아니다.
        self.max_new_tokens = max_new_tokens
        self.max_image_side = max_image_side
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

    def _load_image(self, image_path: Path, max_side: int | None) -> Image.Image:
        image = Image.open(image_path).convert("RGB")
        if max_side is not None and max(image.size) > max_side:
            image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        return image

    def _free_memory(self) -> None:
        """레코드 사이에 이전 입력/출력 텐서가 남아 VRAM이 누적되지 않게 한다."""
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _generate(self, image: Image.Image, user_prompt: str) -> str:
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
        return self._processor.batch_decode(generated, skip_special_tokens=True)[0]

    def judge(self, record: KoAltQRecord, role) -> JudgeResult:
        image_path = self._resolve_image(record)
        user_prompt = build_user_prompt(record, role, include_context=self.include_context)
        text = None
        try:
            text = self._generate(self._load_image(image_path, self.max_image_side), user_prompt)
        except torch.OutOfMemoryError:
            # 리사이즈 후에도 OOM이면(긴 문맥, 다른 프로세스의 VRAM 점유 등) 아래에서
            # 한 번만 절반 크기로 재시도한다. 재시도는 except 블록 밖에서 한다.
            # except 안에서는 traceback이 실패한 _generate 프레임의 텐서를 붙잡고
            # 있어서 empty_cache()로도 VRAM이 반환되지 않는다.
            pass
        finally:
            self._free_memory()

        if text is None:
            half = max((self.max_image_side or max(Image.open(image_path).size)) // 2, 28)
            print(f"[OOM] {record.record_id}: 긴 변 {half}px로 줄여 1회 재시도", file=sys.stderr)
            try:
                # 그래도 실패하면 예외를 그대로 올린다. eval_zeroshot.py는 재실행 시
                # 이미 처리한 레코드를 건너뛴다.
                text = self._generate(self._load_image(image_path, half), user_prompt)
            finally:
                self._free_memory()
        return parse_judge_response(text)
