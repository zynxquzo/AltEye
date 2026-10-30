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

# imp_05: alt 끝의 "이미지" 같은 접미는 중복 판정에서 뗀다(train에서 접미 있는 중복형이 81/136).
_ALT_SUFFIX_RE = re.compile(r"\s*(이미지|사진|아이콘|배너|썸네일|image|icon)\s*$", re.IGNORECASE)
_WS_RE = re.compile(r"\s+")

# imp_08: 가이드라인 v1.1 "번호 접두만 붙고 주 내용이 설명이면 파일명형이 아니다"(예: "5페이지_오디오릴테이프 사진").
_NUMBERED_PAGE_PREFIX_RE = re.compile(r"^[\s/]*\d+\s*페이지_")
# 가이드라인이 파일 관리 흔적으로 든 편집 접미사. 이게 있으면 번호 접두가 있어도 파일명형이다.
_FILE_EDIT_MARK_RE = re.compile(r"_수정|_원본|_복제본|복제_|_v\d|_최종", re.IGNORECASE)

RULE_NAMES = ("empty_alt", "filename_ext", "dup_link_text", "numbered_prefix")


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


def duplicate_link_text_rule(alt_text: str, label: AltLabel, in_link: bool, link_dest: str | None) -> AltLabel:
    """imp_05: 링크 안이고 link_dest가 "X X"처럼 같은 텍스트의 반복이며 alt가 X(끝의 "이미지" 접미 제외)면 중복형으로 보정한다.

    **기각됨(imp_05)**: train에서 정밀도 98%(96/98)였지만 발동한 98건이 서구청·중구청 **2개 페이지**에서 나온 것이었고, val 520건에서는
    한 건도 발동하지 않았다. 코드와 테스트는 기록용으로 남기되 기본 규칙 조합에 넣지 않는다.
    """
    if not in_link or not link_dest:
        return label
    tokens = _WS_RE.sub(" ", link_dest).strip().split(" ")
    half, rem = divmod(len(tokens), 2)
    if half < 1 or rem or tokens[:half] != tokens[half:]:
        return label
    core = _ALT_SUFFIX_RE.sub("", _WS_RE.sub(" ", alt_text).strip()).strip()
    if core and core == " ".join(tokens[:half]):
        return AltLabel.DUPLICATE
    return label


def numbered_prefix_rule(alt_text: str, label: AltLabel) -> AltLabel:
    """imp_08: 파일명형 예측인데 alt가 "N페이지_설명"이고 편집 접미사가 없으면 적절로 되돌린다.

    기준과 한계는 experiments/imp_08_numbered_prefix_rule/config.yaml. 대체 라벨(적절)은 가이드라인 예시 기반의 가정이다.
    """
    if label != AltLabel.FILENAME:
        return label
    if _NUMBERED_PAGE_PREFIX_RE.match(alt_text) and not _FILE_EDIT_MARK_RE.search(alt_text):
        return AltLabel.APPROPRIATE
    return label


def apply_rules(
    alt_text: str, label: AltLabel, rules: Iterable[str], *, in_link: bool = False, link_dest: str | None = None
) -> AltLabel:
    for name in rules:
        if name not in RULE_NAMES:
            raise ValueError(f"알 수 없는 규칙: {name} (가능: {', '.join(RULE_NAMES)})")
        if name == "empty_alt":
            label = constrain_empty_alt(alt_text, label)
        elif name == "filename_ext":
            label = filename_extension_rule(alt_text, label)
        elif name == "numbered_prefix":
            label = numbered_prefix_rule(alt_text, label)
        else:
            label = duplicate_link_text_rule(alt_text, label, in_link, link_dest)
    return label
