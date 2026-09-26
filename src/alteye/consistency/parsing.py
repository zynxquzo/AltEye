"""VLM 텍스트 응답 -> JudgeResult 파싱. Ollama/HF 백엔드가 공유한다."""

from __future__ import annotations

import json
import logging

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


def _iter_json_objects(text: str):
    """`text` 안의 모든 `{`에서 JSON 객체 디코드를 시도해 성공한 것만 순서대로 낸다.

    이전 구현은 `re.compile(r"\\{.*\\}", re.DOTALL)`로 "첫 `{`부터 마지막 `}`까지"를
    통째로 잘라 `json.loads`했다. 모델이 시스템 프롬프트의 출력 형식 예시
    (`{"label": "<7종 라벨 중 정확히 하나>", ...}`)를 답변과 함께 그대로 반복하면,
    실제 답변과 예시가 하나의 `{...}` 구간으로 합쳐져 파싱이 통째로 실패하고
    텍스트 스캔 폴백으로 넘어가 버렸다(2026-09-26 Kaggle 실행에서 52건 전부
    같은 라벨로 나온 사고의 유력한 원인 중 하나 — docs/05_experiments.md 참고).
    `json.JSONDecoder.raw_decode`로 각 `{` 위치에서 독립적으로 디코드하면,
    앞쪽에 잘못된/예시용 JSON이 섞여 있어도 뒤쪽의 실제 답변 JSON을 그 자체로
    찾아낼 수 있다.
    """
    decoder = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(text, i)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            yield obj


def parse_judge_response(text: str) -> JudgeResult:
    """모델 응답에서 라벨/근거를 뽑아낸다. JSON 파싱 실패 시 텍스트에서
    라벨 문자열을 직접 스캔하는 폴백을 쓰고, 그것도 실패하면 불충분형을
    기본값으로 반환한다(부적절 6유형 중 최빈值 — 03_preprocessing.md
    5절에서도 확인된 지배적 소수 클래스라, 파싱 실패를 "적절"로 처리해
    이진 F1을 인위적으로 부풀리는 것보다 안전한 기본값).
    """
    for payload in _iter_json_objects(text):
        label_str = str(payload.get("label", "")).strip()
        for label in AltLabel:
            if label.value == label_str:
                rationale = str(payload.get("rationale", "")).strip() or "(근거 없음)"
                return JudgeResult(label=label, rationale=rationale)

    for label in _LABEL_SCAN_ORDER:
        if label.value in text:
            return JudgeResult(
                label=label,
                rationale=f"[JSON 파싱 실패, 텍스트 스캔으로 복구] {text[:200]}",
            )

    logger.warning("라벨 파싱 완전 실패, 불충분형으로 대체: %r", text[:200])
    return JudgeResult(label=AltLabel.INSUFFICIENT, rationale=f"[파싱 실패, 기본값] {text[:200]}")
