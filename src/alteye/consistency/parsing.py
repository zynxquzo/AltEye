"""VLM 텍스트 응답 -> JudgeResult 파싱. Ollama/HF 백엔드가 공유한다."""

from __future__ import annotations

import json
import logging
import re

from alteye.consistency.base import JudgeResult
from alteye.labels.taxonomy import AltLabel

logger = logging.getLogger(__name__)

# 우선순위 규칙(라벨링 가이드라인 3-2절)과 같은 순서로 스캔해야, 모델
# 응답에 여러 라벨 문자열이 섞여 있을 때(예: rationale에 "적절"이 언급된
# 경우) 실제 의도와 다른 라벨을 잘못 집어내는 사고를 줄일 수 있다.
_LABEL_SCAN_ORDER = [
    AltLabel.FILENAME,
    AltLabel.IRRELEVANT,
    AltLabel.MEANINGLESS,
    AltLabel.DECORATIVE_MISUSE,
    AltLabel.DUPLICATE,
    AltLabel.INSUFFICIENT,
    AltLabel.APPROPRIATE,
]

_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)


def parse_judge_response(text: str) -> JudgeResult:
    """모델 응답에서 라벨/근거를 뽑아낸다. JSON 파싱 실패 시 텍스트에서
    라벨 문자열을 직접 스캔하는 폴백을 쓰고, 그것도 실패하면 불충분형을
    기본값으로 반환한다(부적절 6유형 중 최빈值 — 03_preprocessing.md
    5절에서도 확인된 지배적 소수 클래스라, 파싱 실패를 "적절"로 처리해
    이진 F1을 인위적으로 부풀리는 것보다 안전한 기본값).
    """
    match = _JSON_BLOCK_RE.search(text)
    if match:
        try:
            payload = json.loads(match.group(0))
            label_str = str(payload.get("label", "")).strip()
            rationale = str(payload.get("rationale", "")).strip() or "(근거 없음)"
            for label in AltLabel:
                if label.value == label_str:
                    return JudgeResult(label=label, rationale=rationale)
        except (json.JSONDecodeError, AttributeError):
            pass

    for label in _LABEL_SCAN_ORDER:
        if label.value in text:
            return JudgeResult(
                label=label,
                rationale=f"[JSON 파싱 실패, 텍스트 스캔으로 복구] {text[:200]}",
            )

    logger.warning("라벨 파싱 완전 실패, 불충분형으로 대체: %r", text[:200])
    return JudgeResult(label=AltLabel.INSUFFICIENT, rationale=f"[파싱 실패, 기본값] {text[:200]}")
