"""VLM 판정 프롬프트 조립.

04_model_selection.md 2-3절 결론을 구현한다: HeuristicRoleClassifier가
잡아내는 in_link/link_dest 같은 구조적 신호와 heading_path는 이미지
자체에서 재추출할 수 없으므로 텍스트 프롬프트로 명시적으로 주입한다.
역할 힌트는 최종 판정을 하드 게이팅하지 않고 참고 정보로만 제공한다
(03_preprocessing.md에서 kogl_marker 규칙처럼 부정확한 하드 규칙이
역효과를 낸 사례를 확인했기 때문).
"""

from __future__ import annotations

import re
from pathlib import Path

from alteye.data.schema import KoAltQRecord
from alteye.labels.taxonomy import ImageRole
from alteye.preprocessing.text import (
    has_filename_pattern,
    has_repeated_char_pattern,
    top_level_category,
)

_PROMPT_DIR = Path(__file__).resolve().parents[3] / "configs" / "prompts"

_ROLE_HINT_KO = {
    ImageRole.FUNCTIONAL: "기능적(링크/버튼) — alt는 이미지 묘사가 아니라 목적지·동작을 설명해야 적절",
    ImageRole.INFORMATIVE: "정보전달(본문 삽화 등) — alt에 전달 정보가 담겨야 적절",
    ImageRole.DECORATIVE: "장식적 — alt=\"\"가 적절, 내용성 alt는 장식오용형",
}


# 시스템 프롬프트 버전 -> 파일. 기본값 "v0.8"은 exp_00/exp_01/imp_01이 쓴 프롬프트이고, 바꾸지 않는다(재현성).
# "v1.1"은 8단계 imp_04용으로 가이드라인 v0.9~v1.1 변경분(빈 alt 썸네일 판정 절차, 링크 밖 alt=캡션 -> 중복형,
# 무관형 기준 강화)만 v0.8 프롬프트에 더한 것이다. 두 파일 모두 맨 위 HTML 주석까지 프롬프트에 그대로 들어간다.
PROMPT_VERSION_FILES = {
    "v0.8": "system_instructions.md",
    "v1.1": "system_instructions_v1.1.md",
    # 파인튜닝(exp_02)용 압축 프롬프트. 학습과 추론이 같은 프롬프트를 써야 해서 여기에 등록한다.
    "ft_compact": "system_compact_ft.md",
}


def load_system_instructions(prompt_dir: Path | None = None, version: str = "v0.8") -> str:
    if version not in PROMPT_VERSION_FILES:
        raise ValueError(f"알 수 없는 프롬프트 버전: {version} (가능: {', '.join(PROMPT_VERSION_FILES)})")
    path = (prompt_dir or _PROMPT_DIR) / PROMPT_VERSION_FILES[version]
    return path.read_text(encoding="utf-8")


def build_chat_messages(system_instructions: str, user_prompt: str) -> list[dict]:
    """시스템 프롬프트 + (이미지, 사용자 프롬프트) 메시지. 학습(exp_02)과 추론이 반드시 같은 메시지를 쓰도록 한 곳에 둔다."""
    return [
        {"role": "system", "content": [{"type": "text", "text": system_instructions}]},
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": user_prompt},
            ],
        },
    ]


_WHITESPACE_RE = re.compile(r"\s+")
_MAX_FREE_TEXT_LEN = 200


def _clean_free_text(text: str, max_len: int = _MAX_FREE_TEXT_LEN) -> str:
    """page_title/link_dest 등 스크레이핑 원본 텍스트를 프롬프트에 넣기 전 정리.

    2026-09-27 Kaggle 60건 진단에서 실패한 7건 전부 `page_title`이 24,000~
    44,000자였다(브레드크럼 뒤에 `\\r\\n\\t\\t\\t...`가 수백~수천 번 반복되는
    스크레이핑 잔재, 실제 제목 정보는 없음). 이게 VLM 프롬프트 시퀀스 길이를
    비정상적으로 늘려, bitsandbytes 4bit 커널이 정렬 안 된 시퀀스 길이에서
    메모리를 훨씬 더 쓰는 폴백 경로로 빠지며 이미지 크기와 무관하게 OOM이
    났다(이미지를 96px까지 줄여도 실패 — docs/05_experiments.md 2-9절).
    alt_text는 `preprocessing.text.normalize_alt_text`로 이미 정리되지만,
    page_title/link_dest는 원본 그대로 로더를 거치므로 여기서 정리한다.
    """
    normalized = _WHITESPACE_RE.sub(" ", text).strip()
    if len(normalized) > max_len:
        normalized = normalized[:max_len].rstrip() + "…"
    return normalized


_MAX_ALT_LEN = 500

_EMPTY_ALT_HINT = (
    "(참고: alt가 빈 문자열이다. 이것은 '내용 없는 상투어'가 아니라 alt를 의도적으로 비운 것이다. "
    "시스템 지침의 '빈 alt 썸네일' 규칙대로 판정하라: 이미지가 장식이거나 링크 텍스트가 목적지를 "
    "알려주면 적절, 이미지에 링크 텍스트에 없는 정보가 있을 때만 불충분형.)"
)


def _truncate_alt(text: str, max_len: int = _MAX_ALT_LEN) -> str:
    """프롬프트에 넣을 alt_text를 max_len자로 자르고, 잘렸으면 총 길이를 표시한다.

    2026-10-07: val `r36f5a82429`는 alt_text가 6,119자(페이지 본문 전체)라 프롬프트
    시퀀스가 폭증해 OOM으로 계속 실패했다(정답은 "적절"). page_title과 달리 alt는
    내용 자체가 판정 대상이라 공백 정리가 아니라 길이 제한만 한다. 총 길이를 같이
    알려줘서 모델이 "매우 긴 alt"라는 사실은 알 수 있게 한다. 규칙 기반 힌트
    (파일명/반복 패턴)는 자르기 전 원문 기준으로 계산한다.
    """
    if len(text) <= max_len:
        return text
    return f"{text[:max_len].rstrip()}… (총 {len(text)}자, 이하 생략)"


def build_user_prompt(
    record: KoAltQRecord,
    role: ImageRole,
    include_context: bool = True,
    empty_alt_hint: bool = False,
) -> str:
    """판정 대상 레코드를 프롬프트 텍스트로 조립.

    include_context=False면 heading_path/page_title을 생략한다
    (05_experiments.md exp_01: 문맥 정보 포함 여부 ablation용).
    in_link/link_dest/context_text는 역할 판정과 CTA 규칙에 직결되는
    구조적 신호라 두 조건 모두에서 항상 포함한다.

    empty_alt_hint=True(8단계 imp_01)면 alt가 빈 문자열일 때 그것이 "내용 없는 상투어"가 아니라
    의도적으로 비운 alt라는 설명을 [판정 대상] 아래에 덧붙인다. 설명은 시스템 프롬프트에 이미 있는
    가이드라인 규칙("빈 alt 썸네일")을 이 레코드에 적용하라고 가리킬 뿐, 새 판정 기준이나 학습
    데이터 통계를 넣지 않는다. 기본값 False라 exp_00/exp_01 프롬프트는 바뀌지 않는다.
    """
    lines = ["[문맥]"]
    if include_context:
        category = top_level_category(record.heading_path) or "카테고리 없음"
        page_title = _clean_free_text(record.page_title) if record.page_title else ""
        lines.append(f"페이지 제목: {page_title or '(없음)'}")
        lines.append(f"카테고리: {category}")
    lines.append(f"이 이미지는 링크 안에 있음: {'예' if record.in_link else '아니오'}")
    link_dest = _clean_free_text(record.link_dest) if record.link_dest else ""
    lines.append(f"링크의 표시 텍스트: {link_dest or '(없음)'}")
    lines.append(f"주변 텍스트: {record.context_text or '(없음)'}")
    lines.append(f"역할 분류기 추정: {_ROLE_HINT_KO[role]} (참고용 힌트, 최종 판단은 직접 하라)")

    flags = []
    if has_filename_pattern(record.alt_text):
        flags.append("파일명 패턴 의심")
    if has_repeated_char_pattern(record.alt_text):
        flags.append("반복 문자 패턴 의심")
    if flags:
        lines.append(f"규칙 기반 보조 힌트: {', '.join(flags)} (참고용, 최종 판단은 직접 하라)")

    lines.append("")
    lines.append("[판정 대상]")
    lines.append(f'alt 텍스트: "{_truncate_alt(record.alt_text)}"')
    if empty_alt_hint and not record.alt_text.strip():
        lines.append(_EMPTY_ALT_HINT)
    lines.append("")
    lines.append("위 alt 텍스트가 이 이미지·문맥에서 적절한지 7범주 중 하나로 판정하라.")
    return "\n".join(lines)
