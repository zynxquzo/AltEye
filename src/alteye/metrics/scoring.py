"""평가 지표: 이진 F1 + 7범주 macro-F1.

대회 공식 가중치가 아직 공개되지 않았으므로 competition_score의
binary_weight/macro_weight는 자리 표시 기본값(0.5/0.5)이다. 공식 규정
발표 시 configs/metric.yaml 등에서 값을 조정한다.
"""

from __future__ import annotations

from sklearn.metrics import f1_score

from alteye.labels.taxonomy import AltLabel, BINARY_LABEL_MAP


def _to_binary(labels: list[AltLabel]) -> list[str]:
    return [BINARY_LABEL_MAP[label] for label in labels]


def binary_f1(y_true: list[AltLabel], y_pred: list[AltLabel]) -> float:
    """적절/부적절 이진 접기 후 F1 (positive class = '부적절')."""
    return f1_score(
        _to_binary(y_true),
        _to_binary(y_pred),
        pos_label="부적절",
        average="binary",
        zero_division=0,
    )


def macro_f1_7class(y_true: list[AltLabel], y_pred: list[AltLabel]) -> float:
    """7범주 macro-F1 (소수 클래스도 동일 가중)."""
    labels = [label.value for label in AltLabel]
    return f1_score(
        [label.value for label in y_true],
        [label.value for label in y_pred],
        labels=labels,
        average="macro",
        zero_division=0,
    )


def competition_score(
    y_true: list[AltLabel],
    y_pred: list[AltLabel],
    binary_weight: float = 0.5,
    macro_weight: float = 0.5,
) -> dict[str, float]:
    """이진 F1과 7범주 macro-F1의 가중 합산 점수.

    가중치는 자리 표시 값이며, 공식 규정 발표 후 갱신 필요.
    """
    b_f1 = binary_f1(y_true, y_pred)
    m_f1 = macro_f1_7class(y_true, y_pred)
    return {
        "binary_f1": b_f1,
        "macro_f1_7class": m_f1,
        "weighted_score": binary_weight * b_f1 + macro_weight * m_f1,
    }
