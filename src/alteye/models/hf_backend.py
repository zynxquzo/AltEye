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
import json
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


def tie_lm_head_if_text_backbone_ties(model) -> bool:
    """텍스트 백본은 임베딩 공유(tie)인데 최상위 설정은 아니라서 lm_head가 랜덤 초기화되는 경우를 막는다.

    2026-10-07 Kaggle에서 VARCO-VISION-2.0-1.7B가 `lm_head.weight | MISSING (newly
    initialized)`로 로드돼 출력이 전부 깨진 텍스트였다. 이 모델은 최상위
    `tie_word_embeddings=False`, `text_config.tie_word_embeddings=True`이고 체크포인트에
    lm_head가 없다. Qwen2.5-VL-7B처럼 text_config가 공유가 아니면(lm_head가 체크포인트에
    있음) 건드리지 않는다. 연결했으면 True를 반환한다.
    """
    config = model.config
    text_config = getattr(config, "text_config", None)
    if text_config is None or not getattr(text_config, "tie_word_embeddings", False):
        return False
    if getattr(config, "tie_word_embeddings", False):
        return False
    lm_head = getattr(model, "lm_head", None)
    embeddings = model.get_input_embeddings()
    if lm_head is None or embeddings is None:
        return False
    lm_head.weight = embeddings.weight
    return True


class HFVLMJudge(ConsistencyJudge):
    def __init__(
        self,
        model_name: str,
        images_dir: Path | str | None = None,
        raw_images_dir: Path | str | None = None,
        include_context: bool = True,
        empty_alt_hint: bool = False,
        prompt_version: str = "v0.8",
        device: str = "cpu",
        dtype: torch.dtype = torch.float32,
        max_new_tokens: int = 200,
        load_in_4bit: bool = False,
        max_image_side: int | None = 768,
        raw_response_log: Path | str | None = None,
        debug_image_dir: Path | str | None = None,
        oom_retry_floor: int = 64,
    ):
        self.model_name = model_name
        self.images_dir = Path(images_dir) if images_dir else None
        self.raw_images_dir = Path(raw_images_dir) if raw_images_dir else None
        self.include_context = include_context
        self.empty_alt_hint = empty_alt_hint
        self.prompt_version = prompt_version
        self.device = device
        # 원본 모델 응답 텍스트를 그대로 남긴다 — parse_judge_response가 JSON
        # 파싱에 실패해 텍스트 스캔/기본값으로 넘어갈 때, 실제로 모델이 뭐라고
        # 답했는지(예: 시스템 프롬프트를 그대로 반복하는지) 사후 확인하기 위함.
        # 2026-09-26: val 52건이 전부 "무의미형"으로 나온 사고 조사용으로 추가.
        self.raw_response_log = Path(raw_response_log) if raw_response_log else None
        if self.raw_response_log is not None:
            self.raw_response_log.parent.mkdir(parents=True, exist_ok=True)
        # 리사이즈 후 실제 모델에 들어가는 이미지를 파일로 남긴다 — 종횡비/해상도가
        # 의도대로인지, 이미지가 깨지거나 빈 화면이 아닌지 눈으로 확인하기 위함.
        self.debug_image_dir = Path(debug_image_dir) if debug_image_dir else None
        if self.debug_image_dir is not None:
            self.debug_image_dir.mkdir(parents=True, exist_ok=True)
        # 200이면 JSON({"label", "rationale"} 1문장) 응답에 충분하다. KV 캐시는
        # 토큰당 약 56KB(Qwen2.5-7B: 28층 x KV헤드 4 x 128차원 x K/V x fp16)라
        # 200토큰이어도 약 11MB다. 비전 토큰 수천 개에 비하면 무시할 수준이라
        # OOM 원인이 아니다.
        self.max_new_tokens = max_new_tokens
        self.max_image_side = max_image_side
        # 2026-09-26: --reload-every 1(레코드마다 모델 완전 재로드)로도 특정
        # 레코드가 384px 재시도까지 OOM으로 실패하는 걸 확인했다 — 누적 메모리가
        # 아니라 그 레코드 자체(프롬프트+이미지 조합 시퀀스 길이)가 신선한 모델
        # 기준으로도 VRAM을 넘는다는 뜻이다(bitsandbytes가 "inner dimension이
        # blocksize=64에 정렬되지 않아 느린 폴백 커널로 전환"하는 경고도 같이
        # 떴다 — 특정 시퀀스 길이에서 메모리를 훨씬 많이 쓰는 경로를 탄다).
        # 그래서 1회 재시도 대신, floor 밑으로 내려갈 때까지 계속 절반씩
        # 줄여가며 재시도한다.
        self.oom_retry_floor = oom_retry_floor
        self._system_instructions = load_system_instructions(version=prompt_version)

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
        if tie_lm_head_if_text_backbone_ties(self._model):
            print(f"[tie] {model_name}: lm_head를 임베딩에 연결했습니다", file=sys.stderr)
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
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

    def close(self) -> None:
        """모델/프로세서를 메모리에서 내린다.

        `judge()`가 지역 변수만 쓰고 인스턴스에 텐서를 남기지 않아 레코드
        사이 누수는 없지만(리뷰 완료, 2026-09-26), CUDA 캐싱 할당자는
        레코드마다 다른 이미지 크기(가변 비전 토큰 수)로 인해 예약(reserved)
        메모리가 점점 파편화될 수 있다. 대량 실행에서는 eval_zeroshot.py가
        N건마다 이 메서드로 모델을 내렸다가 다시 로드해(`--reload-every`)
        예약 메모리를 원점으로 되돌린다.
        """
        del self._model
        del self._processor
        self._free_memory()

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

    def _debug_save_image(self, record_id: str, image: Image.Image) -> None:
        if self.debug_image_dir is None:
            return
        try:
            image.save(self.debug_image_dir / f"{record_id}.png")
        except Exception as e:  # noqa: BLE001 - 디버그 편의 기능이 판정을 막으면 안 됨
            print(f"[DEBUG] {record_id}: 디버그 이미지 저장 실패: {e}", file=sys.stderr)

    def _log_raw_response(self, record_id: str, text: str) -> None:
        if self.raw_response_log is None:
            return
        with open(self.raw_response_log, "a", encoding="utf-8") as f:
            f.write(json.dumps({"record_id": record_id, "raw_text": text}, ensure_ascii=False) + "\n")

    def judge(self, record: KoAltQRecord, role) -> JudgeResult:
        image_path = self._resolve_image(record)
        user_prompt = build_user_prompt(
            record, role, include_context=self.include_context, empty_alt_hint=self.empty_alt_hint
        )
        side = self.max_image_side or max(Image.open(image_path).size)
        text = None
        attempt = 0
        while True:
            image = self._load_image(image_path, side)
            tag = record.record_id if attempt == 0 else f"{record.record_id}_retry{side}"
            self._debug_save_image(tag, image)
            try:
                text = self._generate(image, user_prompt)
            except torch.OutOfMemoryError:
                # except 안에서는 traceback이 실패한 _generate 프레임의 텐서를
                # 붙잡고 있어서 empty_cache()로도 VRAM이 반환되지 않는다. 다음
                # 크기로 재시도할지 판단은 이 블록 밖(아래 if text is not None)에서 한다.
                pass
            finally:
                self._free_memory()

            if text is not None:
                break

            attempt += 1
            next_side = side // 2
            if next_side < self.oom_retry_floor:
                # 2026-09-26: --reload-every 1(레코드마다 모델 완전 재로드)로 확인한
                # 결과, 이 실패는 레코드 간 메모리 누적이 아니라 이 레코드 자체(그
                # 시퀀스 길이에서 bitsandbytes가 정렬 조건을 못 맞춰 느린 폴백
                # 커널로 전환하며 메모리를 더 쓰는 것으로 추정)의 문제다. floor
                # 밑으로는 이미지를 더 줄여도 의미가 없으므로 포기하고 예외를
                # 올린다. eval_zeroshot.py는 재실행 시 이미 처리한 레코드를
                # 건너뛰므로, 이 레코드만 다시 실패하고 나머지는 계속 진행된다.
                raise RuntimeError(
                    f"{record.record_id}: OOM {attempt}회 재시도(최소 {side}px)에도 "
                    "실패해 포기함"
                )
            print(
                f"[OOM] {record.record_id}: {attempt}번째 재시도, 긴 변 {next_side}px로 줄임",
                file=sys.stderr,
            )
            side = next_side

        self._log_raw_response(record.record_id, text)
        return parse_judge_response(text)
