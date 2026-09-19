"""HeuristicRoleClassifier ablation: kogl_marker 규칙 기여도 검증.

데이터셋에는 ImageRole(functional/informative/decorative) 자체의 정답
라벨이 없으므로, role 예측을 가이드라인 기반 고정 규칙으로 최종 이진
라벨(적절/부적절)에 매핑하는 프록시(proxy)를 두고, 그 F1을 실제 7범주
라벨(data/raw/train/records.jsonl)로 채점한다:

  - FUNCTIONAL: alt_text가 link_dest에 포함되면(접미 "이미지/아이콘" 제거
    후 비교) 중복형 프록시로 '부적절', 아니면 '적절'.
    (가이드라인 3-3절 "그래픽 썸네일" 규칙)
  - DECORATIVE: alt_text가 비어있지 않으면 장식오용형 프록시로 '부적절',
    비어있으면 '적절'. (가이드라인 3-3절 "장식성" 규칙)
  - INFORMATIVE: 항상 '적절' (다수 클래스 베이스라인 — role 예측 자체는
    이 분기를 구분하지 못하므로 ablation 대상 밖)

두 변형을 비교한다:
  A. 현재 heuristic.py 그대로 (kogl_marker=True -> DECORATIVE)
  B. kogl_marker 규칙 제거 (kogl_marker 무시, 항상 INFORMATIVE로 폴백)

사용법: python scripts/ablation_role_classifier.py
"""

from __future__ import annotations

import re

from alteye.data.loader import load_records
from alteye.data.schema import KoAltQRecord
from alteye.labels.taxonomy import BINARY_LABEL_MAP, ImageRole

_SUFFIX_RE = re.compile(r"(이미지|아이콘)$")


def predict_role_with_kogl_rule(record: KoAltQRecord) -> ImageRole:
    """현재 heuristic.py 로직 (kogl_marker -> DECORATIVE 포함)."""
    if record.in_link and record.link_dest:
        return ImageRole.FUNCTIONAL
    if record.kogl_marker:
        return ImageRole.DECORATIVE
    return ImageRole.INFORMATIVE


def predict_role_without_kogl_rule(record: KoAltQRecord) -> ImageRole:
    """kogl_marker 규칙을 뺀 변형 (kogl_marker 신호 자체를 무시)."""
    if record.in_link and record.link_dest:
        return ImageRole.FUNCTIONAL
    return ImageRole.INFORMATIVE


def proxy_binary_label(record: KoAltQRecord, role: ImageRole) -> str:
    alt = record.alt_text.strip()
    if role == ImageRole.FUNCTIONAL:
        alt_core = _SUFFIX_RE.sub("", alt).strip()
        if alt_core and alt_core in record.link_dest:
            return "부적절"
        return "적절"
    if role == ImageRole.DECORATIVE:
        return "부적절" if alt else "적절"
    return "적절"


def binary_f1_from_strings(y_true_labels, y_pred_binary_strings) -> float:
    """binary_f1(metrics.scoring)은 y_pred도 AltLabel을 요구하는데, 프록시는
    이진 문자열('적절'/'부적절')을 직접 만들므로 여기서 따로 채점한다."""
    from sklearn.metrics import f1_score

    y_true_binary = [BINARY_LABEL_MAP[label] for label in y_true_labels]
    return f1_score(
        y_true_binary, y_pred_binary_strings, pos_label="부적절", average="binary", zero_division=0
    )


def main() -> None:
    records = load_records("data/raw/train/records.jsonl")
    labeled = [r for r in records if r.label is not None]
    print(f"라벨 있는 레코드: {len(labeled)}건\n")

    kogl_true_n = sum(1 for r in labeled if r.kogl_marker)
    print(f"kogl_marker=True 레코드: {kogl_true_n}건 ({kogl_true_n/len(labeled):.1%})\n")

    y_true = [r.label for r in labeled]
    for name, role_fn in [
        ("A. 현재 (kogl_marker -> DECORATIVE 포함)", predict_role_with_kogl_rule),
        ("B. kogl_marker 규칙 제거", predict_role_without_kogl_rule),
    ]:
        y_pred_binary = [proxy_binary_label(r, role_fn(r)) for r in labeled]
        f1 = binary_f1_from_strings(y_true, y_pred_binary)
        print(f"{name}: 프록시 이진 F1 = {f1:.4f}")

    print("\n--- kogl_marker=True 레코드만 따로 본 실제 라벨 분포 ---")
    from collections import Counter

    kogl_labels = Counter(BINARY_LABEL_MAP[r.label] for r in labeled if r.kogl_marker)
    for lab, c in kogl_labels.most_common():
        print(f"  {lab}: {c} ({c/kogl_true_n:.1%})")

    print(
        "\n--- DECORATIVE 분기가 실제로 적용되는 부분집합"
        " (kogl_marker=True, FUNCTIONAL 조건 미해당) ---"
    )
    decorative_branch = [
        r for r in labeled if r.kogl_marker and not (r.in_link and r.link_dest)
    ]
    empty = [r for r in decorative_branch if not r.alt_text.strip()]
    nonempty = [r for r in decorative_branch if r.alt_text.strip()]
    print(f"  전체 {len(decorative_branch)}건 (빈 alt {len(empty)} / 비어있지 않은 alt {len(nonempty)})")
    for name, group in [("빈 alt", empty), ("비어있지 않은 alt", nonempty)]:
        c = Counter(BINARY_LABEL_MAP[r.label] for r in group)
        total = len(group) or 1
        parts = ", ".join(f"{k} {v}건({v/total:.1%})" for k, v in c.most_common())
        print(f"  {name}: {parts}")
    print(
        "  -> DECORATIVE 규칙 가정(빈 alt=적절, 비어있지 않은 alt=부적절)과"
        " 실제 다수 라벨 방향이 반대임에 주목."
    )


if __name__ == "__main__":
    main()
