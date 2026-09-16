"""규칙 기반 베이스라인 역할 분류기.

학습된 분류기가 준비되기 전까지 파이프라인을 끝까지 돌려볼 수 있도록
in_link/kogl_marker 등 메타데이터만으로 대략적인 역할을 추정한다.
실제 데이터로 성능을 보고 나서 학습 기반 분류기로 교체할 예정.
"""

from __future__ import annotations

from alteye.data.schema import KoAltQRecord
from alteye.labels.taxonomy import ImageRole
from alteye.role_classifier.base import RoleClassifier


class HeuristicRoleClassifier(RoleClassifier):
    def predict(self, record: KoAltQRecord) -> ImageRole:
        if record.in_link and record.link_dest:
            return ImageRole.FUNCTIONAL
        if record.kogl_marker:
            return ImageRole.DECORATIVE
        return ImageRole.INFORMATIVE
