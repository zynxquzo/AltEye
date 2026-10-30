"""한 건의 (이미지, alt, 문맥)을 받아 라벨을 돌려주는 서비스 엔진.

모델은 한 번에 한 요청만 처리한다(GPU 한 장, 4bit 7B). 그래서 락으로 직렬화하고, 대기가 길어지면 503으로 돌려보낸다.
실패는 라벨을 추측해서 채우지 않고 오류 코드로 알린다. "판정 불가"를 "적절"로 돌려주면 접근성 검사 도구가 잘못 통과시키기 때문이다.
"""

from __future__ import annotations

import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from alteye.consistency.base import ConsistencyJudge
from alteye.consistency.postprocess import RULE_NAMES, apply_rules
from alteye.data.schema import KoAltQRecord
from alteye.labels.taxonomy import BINARY_LABEL_MAP, AltLabel
from alteye.preprocessing.image_io import process_image, sniff_image_format
from alteye.role_classifier.heuristic import HeuristicRoleClassifier

MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_ALT_CHARS = 500  # prompts._MAX_ALT_LEN과 같다. 넘으면 프롬프트에서 잘리므로 경고한다


class ServiceError(Exception):
    """API가 그대로 오류 응답으로 바꾸는 예외. code는 클라이언트가 분기할 수 있는 고정 문자열이다."""

    def __init__(self, code: str, message: str, status: int):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status = status


@dataclass
class JudgeInput:
    alt_text: str
    image_bytes: bytes
    page_title: str = ""
    context_text: str = ""
    in_link: bool = False
    link_dest: str = ""
    heading_path: str = ""


@dataclass
class JudgeOutput:
    label: AltLabel
    binary: str
    rationale: str
    warnings: list[str] = field(default_factory=list)
    rules_applied: list[str] = field(default_factory=list)
    latency_ms: int = 0


class JudgeEngine:
    def __init__(
        self,
        judge_factory,
        model_tag: str,
        rules: Iterable[str] = (),
        queue_timeout_sec: float = 60.0,
    ):
        """judge_factory(images_dir) -> ConsistencyJudge. 이미지는 요청마다 임시 디렉터리에 표준화해 저장하고 judge가 거기서 읽는다."""
        for r in rules:
            if r not in RULE_NAMES:
                raise ValueError(f"알 수 없는 규칙: {r}")
        self.model_tag = model_tag
        self.rules = tuple(rules)
        self.queue_timeout_sec = queue_timeout_sec
        self._tmp = tempfile.TemporaryDirectory(prefix="alteye_")
        self._images_dir = Path(self._tmp.name)
        self._judge: ConsistencyJudge = judge_factory(self._images_dir)
        self._roles = HeuristicRoleClassifier()
        self._lock = threading.Lock()

    def judge(self, req: JudgeInput) -> JudgeOutput:
        t0 = time.perf_counter()
        warnings: list[str] = []
        if len(req.image_bytes) == 0:
            raise ServiceError("image_empty", "이미지가 비어 있습니다.", 422)
        if len(req.image_bytes) > MAX_IMAGE_BYTES:
            raise ServiceError("image_too_large", f"이미지는 {MAX_IMAGE_BYTES // (1024 * 1024)}MB 이하여야 합니다.", 413)
        if sniff_image_format(req.image_bytes) is None:
            raise ServiceError("image_unreadable", "이미지 형식을 알 수 없습니다(png, jpg, gif, bmp, webp, svg 지원).", 422)

        record_id = "q" + uuid.uuid4().hex[:12]
        src = self._images_dir / f"{record_id}.upload"
        src.write_bytes(req.image_bytes)
        processed = None
        try:
            res = process_image(record_id, src, self._images_dir)
            if res.output_path is None:
                raise ServiceError("image_unreadable", f"이미지를 열 수 없습니다: {res.reason}", 422)
            processed = res.output_path
            if res.status in ("rasterized", "repaired"):
                warnings.append(f"image_{res.status}")

            record = KoAltQRecord(
                record_id=record_id,
                image_file=processed.name,
                alt_text=req.alt_text.strip(),
                page_title=req.page_title,
                context_text=req.context_text[:500],
                in_link=req.in_link,
                link_dest=req.link_dest,
                heading_path=req.heading_path,
            )
            if len(req.alt_text) > MAX_ALT_CHARS:
                warnings.append("alt_truncated")
            if not (req.context_text.strip() or req.page_title.strip() or req.heading_path.strip()):
                warnings.append("context_missing")
            if not req.alt_text.strip():
                warnings.append("alt_empty")

            role = self._roles.predict(record)
            if not self._lock.acquire(timeout=self.queue_timeout_sec):
                raise ServiceError("busy", "요청이 몰려 있습니다. 잠시 뒤 다시 시도하세요.", 503)
            try:
                result = self._judge.judge(record, role)
            except Exception as e:  # noqa: BLE001 - OOM, 모델 오류 등 어떤 실패도 라벨 없이 오류로 알린다
                raise ServiceError("model_failure", f"판정 중 오류: {type(e).__name__}: {e}", 503) from e
            finally:
                self._lock.release()
        finally:
            src.unlink(missing_ok=True)
            if processed is not None:
                processed.unlink(missing_ok=True)

        if result.rationale.startswith(("[파싱 실패", "[JSON 파싱 실패")):
            warnings.append("parse_fallback")
        # 규칙을 하나씩 적용해 실제로 라벨을 바꾼 규칙만 응답에 알린다
        label, applied = result.label, []
        for rule in self.rules:
            changed = apply_rules(record.alt_text, label, [rule], in_link=record.in_link, link_dest=record.link_dest)
            if changed != label:
                applied.append(rule)
                label = changed
        return JudgeOutput(
            label=label,
            binary=BINARY_LABEL_MAP[label],
            rationale=result.rationale,
            warnings=warnings,
            rules_applied=applied,
            latency_ms=int((time.perf_counter() - t0) * 1000),
        )

    def close(self) -> None:
        close = getattr(self._judge, "close", None)
        if close:
            close()
        self._tmp.cleanup()
