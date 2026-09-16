"""파이프라인 배선 검증용 더미 판정기.

실제 VLM 없이도 role_classifier -> consistency -> metrics 전체 흐름이
동작하는지 확인하는 용도. 데이터/모델이 준비되면 교체한다.
"""

from __future__ import annotations

import random

from alteye.consistency.base import ConsistencyJudge, JudgeResult
from alteye.data.schema import KoAltQRecord
from alteye.labels.taxonomy import AltLabel, ImageRole


class RandomJudge(ConsistencyJudge):
    def __init__(self, seed: int = 0):
        self._rng = random.Random(seed)

    def judge(self, record: KoAltQRecord, role: ImageRole) -> JudgeResult:
        label = self._rng.choice(list(AltLabel))
        return JudgeResult(label=label, rationale=f"[더미] role={role.value} 기반 무작위 판정")
