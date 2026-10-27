"""LoRA 설정. 언어 디코더에만 적용하고 비전 인코더는 제외한다."""

from __future__ import annotations

from peft import LoraConfig

# Qwen2.5-VL의 비전 블록(`...visual.blocks.N.mlp`)도 gate_proj/up_proj/down_proj라는 같은 이름을 쓴다.
# 이름 목록으로 지정하면 비전 MLP까지 LoRA가 붙어 configs/qlora.yaml의 "비전 인코더는 대상에서 제외"와
# 어긋나므로, 경로에 `visual`이 들어간 모듈을 제외하는 정규식을 쓴다. (peft는 문자열을 fullmatch한다.)
LM_ONLY_TARGET_REGEX = r"^(?!.*visual).*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"


def make_lora_config(lora_cfg: dict) -> LoraConfig:
    return LoraConfig(
        r=lora_cfg["r"],
        lora_alpha=lora_cfg["alpha"],
        lora_dropout=lora_cfg["dropout"],
        target_modules=LM_ONLY_TARGET_REGEX,
        task_type="CAUSAL_LM",
    )
