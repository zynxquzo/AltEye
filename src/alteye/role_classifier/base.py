"""1단계: 이미지 역할 분류(functional/informative/decorative) 인터페이스.

in_link / link_dest / heading_path / context_text 등 메타데이터를 입력받아
이미지가 페이지 내에서 어떤 역할을 하는지 먼저 판정한다. 이 결과에 따라
2단계 정합성 판정에 서로 다른 평가 기준을 적용한다.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from alteye.data.schema import KoAltQRecord
from alteye.labels.taxonomy import ImageRole


class RoleClassifier(ABC):
    @abstractmethod
    def predict(self, record: KoAltQRecord) -> ImageRole:
        """단일 레코드의 이미지 역할을 예측."""
        raise NotImplementedError

    def predict_batch(self, records: list[KoAltQRecord]) -> list[ImageRole]:
        return [self.predict(r) for r in records]
