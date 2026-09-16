"""2단계: (이미지, alt, 문맥) 정합성 판정 인터페이스.

1단계에서 얻은 ImageRole에 따라 다른 판정 기준(프롬프트)을 멀티모달
모델에 적용해 최종 7범주 라벨과 판정 근거 1문장을 생성한다.
모델은 아직 미선정 상태이므로, 실제 백엔드(Qwen2-VL/InternVL 등 HF
파이프라인, Ollama 로컬 서빙)는 이 인터페이스를 구현하는 형태로 이후에
추가한다.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from alteye.data.schema import KoAltQRecord
from alteye.labels.taxonomy import AltLabel, ImageRole


@dataclass
class JudgeResult:
    label: AltLabel
    rationale: str


class ConsistencyJudge(ABC):
    @abstractmethod
    def judge(self, record: KoAltQRecord, role: ImageRole) -> JudgeResult:
        """역할별 기준을 적용해 최종 라벨과 판정 근거를 반환."""
        raise NotImplementedError

    def judge_batch(
        self, records: list[KoAltQRecord], roles: list[ImageRole]
    ) -> list[JudgeResult]:
        return [self.judge(r, role) for r, role in zip(records, roles)]
