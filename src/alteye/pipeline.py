"""1단계(역할 분류) -> 2단계(정합성 판정)를 잇는 얇은 오케스트레이션 레이어."""

from __future__ import annotations

from alteye.consistency.base import ConsistencyJudge, JudgeResult
from alteye.data.schema import KoAltQRecord
from alteye.role_classifier.base import RoleClassifier


def run_pipeline(
    records: list[KoAltQRecord],
    role_classifier: RoleClassifier,
    judge: ConsistencyJudge,
) -> list[JudgeResult]:
    roles = role_classifier.predict_batch(records)
    return judge.judge_batch(records, roles)
