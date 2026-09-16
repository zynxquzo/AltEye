"""Ollama로 서빙되는 로컬 GGUF VLM을 백엔드로 쓰는 판정기 (자리 표시).

최종 데모/재현 목표: QLoRA로 파인튜닝한 모델을 GGUF로 양자화해 Ollama에
등록하고, 이 클래스가 `ollama.chat(...)`으로 이미지+프롬프트를 보내
라벨/근거를 받아온다. 모델이 아직 선정되지 않았으므로 인터페이스만
정의해 두고, 실제 호출부는 모델 선정 후 구현한다.
"""

from __future__ import annotations

from alteye.consistency.base import ConsistencyJudge, JudgeResult
from alteye.data.schema import KoAltQRecord
from alteye.labels.taxonomy import ImageRole


class OllamaVLMJudge(ConsistencyJudge):
    def __init__(self, model_name: str, host: str = "http://localhost:11434"):
        self.model_name = model_name
        self.host = host

    def judge(self, record: KoAltQRecord, role: ImageRole) -> JudgeResult:
        raise NotImplementedError(
            "모델 선정 및 프롬프트 템플릿 확정 후 구현 예정 "
            f"(model={self.model_name}, host={self.host})"
        )
