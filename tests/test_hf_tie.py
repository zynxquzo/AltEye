from types import SimpleNamespace

import torch

from alteye.models.hf_backend import tie_lm_head_if_text_backbone_ties


class _FakeModel:
    def __init__(self, top_tie: bool, text_tie: bool):
        self.config = SimpleNamespace(
            tie_word_embeddings=top_tie,
            text_config=SimpleNamespace(tie_word_embeddings=text_tie),
        )
        self.embed = torch.nn.Embedding(10, 4)
        self.lm_head = torch.nn.Linear(4, 10, bias=False)

    def get_input_embeddings(self):
        return self.embed


def test_ties_when_only_text_backbone_ties():
    # VARCO-VISION-2.0-1.7B: 최상위 False, text_config True, lm_head가 체크포인트에 없음
    model = _FakeModel(top_tie=False, text_tie=True)
    assert tie_lm_head_if_text_backbone_ties(model) is True
    assert model.lm_head.weight is model.embed.weight


def test_does_not_touch_untied_text_backbone():
    # Qwen2.5-VL-7B: text_config가 공유가 아니라 lm_head가 체크포인트에 있다
    model = _FakeModel(top_tie=False, text_tie=False)
    before = model.lm_head.weight
    assert tie_lm_head_if_text_backbone_ties(model) is False
    assert model.lm_head.weight is before


def test_noop_when_top_level_already_ties():
    model = _FakeModel(top_tie=True, text_tie=True)
    before = model.lm_head.weight
    assert tie_lm_head_if_text_backbone_ties(model) is False
    assert model.lm_head.weight is before
