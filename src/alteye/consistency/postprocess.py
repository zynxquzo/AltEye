"""8단계(개선) 규칙 기반 후처리: 모델 예측 라벨을 데이터에서 확인된 규칙으로 보정한다.

07_error_analysis.md의 H1/H2에서 나온 규칙이다. 규칙의 근거 수치는 **train split에서만**
`scripts/rule_stats.py`로 계산하고, val은 평가에만 쓴다(누수 방지).

주의: 이 규칙들은 모델 성능이 아니라 **데이터 분포를 이용한 보정**이다. 결과를 모델 개선과
섞어 해석하면 안 된다. 그래서 프롬프트 개선(imp_01)과 분리해서 측정한다.
"""

from __future__ import annotations

import re
from typing import Iterable

from alteye.labels.taxonomy import AltLabel

# 07_error_analysis.md 3절에서 확인한 확장자 집합. text.py의 `_FILENAME_EXT_RE`는 `.do/.es/.php`까지
# 포함해 범위가 더 넓다. 여기서는 train에서 정밀도를 확인한 집합만 쓴다.
IMAGE_EXT_RE = re.compile(r"\.(jpg|jpeg|png|gif|bmp|svg|webp)\b", re.IGNORECASE)

# imp_02: 빈 alt의 정답은 학습 데이터에서 적절/불충분형뿐이다(scripts/rule_stats.py).
EMPTY_ALT_ALLOWED = frozenset({AltLabel.APPROPRIATE, AltLabel.INSUFFICIENT})
# 허용 범위를 벗어난 예측은 이 라벨로 보낸다. 모델의 2순위 후보를 모르기 때문에 train에서 더 흔한
# 쪽(적절)으로 보내는 단순 규칙이다.
EMPTY_ALT_FALLBACK = AltLabel.APPROPRIATE

RULE_NAMES = ("empty_alt", "filename_ext")


def constrain_empty_alt(alt_text: str, label: AltLabel) -> AltLabel:
    """imp_02: alt가 비어 있는데 적절/불충분형이 아닌 라벨이면 적절로 보정한다."""
    if alt_text.strip():
        return label
    if label in EMPTY_ALT_ALLOWED:
        return label
    return EMPTY_ALT_FALLBACK


def filename_extension_rule(alt_text: str, label: AltLabel) -> AltLabel:
    """imp_03: alt에 이미지 확장자(.jpg/.png/...)가 있으면 파일명형으로 보정한다."""
    if IMAGE_EXT_RE.search(alt_text):
        return AltLabel.FILENAME
    return label


_RULES = {
    "empty_alt": constrain_empty_alt,
    "filename_ext": filename_extension_rule,
}


def apply_rules(alt_text: str, label: AltLabel, rules: Iterable[str]) -> AltLabel:
    for name in rules:
        if name not in _RULES:
            raise ValueError(f"알 수 없는 규칙: {name} (가능: {', '.join(RULE_NAMES)})")
        label = _RULES[name](alt_text, label)
    return label
