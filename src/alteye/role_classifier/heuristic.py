"""규칙 기반 베이스라인 역할 분류기.

학습된 분류기가 준비되기 전까지 파이프라인을 끝까지 돌려볼 수 있도록
in_link 등 메타데이터만으로 대략적인 역할을 추정한다. 실제 데이터로
성능을 보고 나서 학습 기반 분류기로 교체할 예정.

in_link/link_dest 조건: link_dest(링크의 표시 텍스트)가 함께 있을 때만
FUNCTIONAL로 본다. 이미지가 링크의 유일한 콘텐츠(link_dest 없음)면
가이드라인상 중복 낭독이 생기지 않으므로 이 분기에 넣지 않는다
(02_eda.md 4절 "중복형은 링크 안에서만 발생" 확인, docs/03_preprocessing.md
"HeuristicRoleClassifier 재검토" 절 참고). 이 조건은 이미 해당 근거로
구현되어 있어 별도 변경이 필요 없다고 03단계에서 재확인했다.

kogl_marker -> DECORATIVE 규칙은 03단계 ablation에서 제거했다: EDA에서
kogl_marker가 최종 라벨과 무상관(66~68%로 거의 동일)임을 확인했고,
그 규칙이 실제로 적용되는 부분집합(kogl_marker=True, FUNCTIONAL 조건
미해당 225건)을 뜯어봐도 "빈 alt=적절, 비어있지 않은 alt=부적절"이라는
규칙의 가정과 실제 다수 라벨 방향이 반대였다(빈 alt 57.7%가 부적절,
비어있지 않은 alt 61.3%가 적절). 프록시 이진 F1만 보면 이 규칙을 포함한
쪽이 더 높게 나오지만(0.5261 vs 0.4853, scripts/ablation_role_classifier.py),
이는 규칙이 재현율을 정밀도와 맞바꾸는 부작용이지 실제 신호가 아니라고
판단해 규칙을 제거했다. 자세한 근거는 docs/03_preprocessing.md 참고.
"""

from __future__ import annotations

from alteye.data.schema import KoAltQRecord
from alteye.labels.taxonomy import ImageRole
from alteye.role_classifier.base import RoleClassifier


class HeuristicRoleClassifier(RoleClassifier):
    def predict(self, record: KoAltQRecord) -> ImageRole:
        if record.in_link and record.link_dest:
            return ImageRole.FUNCTIONAL
        return ImageRole.INFORMATIVE
