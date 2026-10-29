"""exp_03: 클래스 불균형을 다루는 샘플별 손실 가중치.

손실은 정답 JSON 토큰 평균(샘플당 하나)이라 샘플 단위로 가중치를 곱하면 클래스 가중 손실이 된다.
빈도의 역수를 그대로 쓰면 7건짜리 클래스가 1,251건짜리 클래스보다 180배 무거워져 소수 샘플 몇 건을 외우게 되므로,
역빈도의 `power`제곱(기본 0.5 = 제곱근)을 쓰고 평균이 1이 되게 정규화한 뒤 `cap`으로 상한을 둔다.
"""

from __future__ import annotations

import collections
from typing import Sequence


def class_weights(labels: Sequence[str], power: float = 0.5, cap: float = 5.0) -> dict[str, float]:
    """라벨별 가중치. 학습 샘플 전체에 대한 평균이 1이 되도록 정규화한 뒤 cap으로 자른다(자른 뒤 평균은 1보다 약간 작아진다)."""
    if not labels:
        raise ValueError("라벨이 비어 있음")
    counts = collections.Counter(labels)
    raw = {c: (1.0 / n) ** power for c, n in counts.items()}
    mean = sum(raw[c] * n for c, n in counts.items()) / len(labels)
    return {c: min(cap, raw[c] / mean) for c in counts}


def sample_weights(labels: Sequence[str], power: float = 0.5, cap: float = 5.0) -> list[float]:
    w = class_weights(labels, power, cap)
    return [w[c] for c in labels]
