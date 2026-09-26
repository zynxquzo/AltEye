from alteye.models.dummy import RandomJudge

__all__ = ["RandomJudge", "OllamaVLMJudge", "HFVLMJudge"]


def __getattr__(name: str):
    # 백엔드별 무거운/선택 의존성(ollama, torch+transformers)은 실제로 쓸 때만 import한다.
    # (Kaggle에는 ollama가 없어서 즉시 import하면 hf 백엔드까지 못 쓰게 됨)
    if name == "HFVLMJudge":
        from alteye.models.hf_backend import HFVLMJudge

        return HFVLMJudge
    if name == "OllamaVLMJudge":
        from alteye.models.ollama_backend import OllamaVLMJudge

        return OllamaVLMJudge
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
