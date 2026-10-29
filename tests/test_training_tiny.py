"""exp_02 학습 코드 검증 — GPU와 7B 가중치 없이, 실제 프로세서(토크나이저·이미지 전처리) + 작은 랜덤 Qwen2.5-VL로 돌린다.

확인하는 것: 손실이 정답 JSON 토큰에만 걸리는지, LoRA가 언어 모델에만 붙는지, 역전파가 LoRA에만 흐르는지,
체크포인트에서 재개한 결과가 끊김 없이 학습한 결과와 같은지. 프로세서는 HF에서 받아야 해서 못 받으면 건너뛴다.
"""

from __future__ import annotations

import copy

import pytest
import torch
from PIL import Image

from alteye.consistency.prompts import build_chat_messages, load_system_instructions
from alteye.data.schema import KoAltQRecord
from alteye.labels.taxonomy import AltLabel, ImageRole
from alteye.training.data import IM_END, SFTDataset, build_sft_example, build_target_text, collate_single
from alteye.training.loop import (
    TrainConfig,
    epoch_order,
    latest_checkpoint,
    make_lr_lambda,
    run_training,
    total_steps,
)
from alteye.training.lora import LM_ONLY_TARGET_REGEX, make_lora_config

transformers = pytest.importorskip("transformers")
peft = pytest.importorskip("peft")


@pytest.fixture(scope="module")
def processor():
    try:
        return transformers.AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct")
    except Exception as e:  # noqa: BLE001 - 네트워크/torchvision 없음 등은 건너뛴다
        pytest.skip(f"프로세서를 로드할 수 없음: {type(e).__name__}")


def _tiny_model(seed: int = 0):
    torch.manual_seed(seed)
    cfg = transformers.Qwen2_5_VLConfig(
        text_config=dict(
            hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
            num_key_value_heads=2, vocab_size=152064, max_position_embeddings=4096,
            rope_scaling={"type": "mrope", "mrope_section": [2, 3, 3]},
        ),
        vision_config=dict(
            depth=2, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64, patch_size=14,
            spatial_merge_size=2, temporal_patch_size=2, window_size=112, fullatt_block_indexes=[1], in_channels=3,
        ),
    )
    return transformers.Qwen2_5_VLForConditionalGeneration(cfg)


def _lora_model(seed: int = 0):
    model = _tiny_model(seed)
    torch.manual_seed(seed)
    return peft.get_peft_model(
        model, make_lora_config({"r": 4, "alpha": 8, "dropout": 0.0})
    )


def _records(tmp_path, n=4):
    labels = [AltLabel.APPROPRIATE, AltLabel.INSUFFICIENT, AltLabel.MEANINGLESS, AltLabel.DUPLICATE]
    records = []
    for i in range(n):
        name = f"img{i}.png"
        Image.new("RGB", (60 + 10 * i, 40 + 6 * i), (30 * i, 80, 160)).save(tmp_path / name)
        records.append(
            KoAltQRecord(
                record_id=f"r{i}", image_file=name, alt_text=f"대체 텍스트 {i}", page_title="제목",
                context_text="주변 텍스트", label=labels[i % len(labels)],
            )
        )
    return records


def _dataset(processor, tmp_path, n=4):
    records = _records(tmp_path, n)
    return SFTDataset(
        records, [ImageRole.INFORMATIVE] * n, processor, load_system_instructions(version="ft_compact"),
        images_dir=None, raw_images_dir=tmp_path, max_image_side=512,
    )


def test_loss_is_only_on_target_json_tokens(processor, tmp_path):
    ds = _dataset(processor, tmp_path, 1)
    ex = ds[0]
    labels, ids = ex["labels"][0], ex["input_ids"][0]
    target_ids = ids[labels != -100]
    decoded = processor.tokenizer.decode(target_ids)
    assert decoded == build_target_text(ds.records[0].label) + IM_END
    # 정답 앞의 모든 토큰(시스템·이미지·사용자 프롬프트)은 손실 제외
    first = int((labels != -100).nonzero()[0])
    assert (labels[:first] == -100).all()
    # 이미지 토큰 수와 pixel_values가 맞아야 한다(추론과 같은 방식으로 전처리됨)
    n_img = int((ids == processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")).sum())
    assert n_img == int(ex["image_grid_thw"].prod()) // 4


def test_training_prompt_matches_inference_prompt(processor, tmp_path):
    ds = _dataset(processor, tmp_path, 1)
    ex = ds[0]
    # 추론 경로(HFVLMJudge._generate)와 같은 함수·같은 입력으로 만든 프롬프트 토큰이 학습 입력의 앞부분과 같아야 한다.
    from alteye.consistency.prompts import build_user_prompt

    user_prompt = build_user_prompt(ds.records[0], ImageRole.INFORMATIVE)
    messages = build_chat_messages(ds.system_instructions, user_prompt)
    prompt_text = processor.apply_chat_template(messages, add_generation_prompt=True)
    image = Image.open(tmp_path / "img0.png").convert("RGB")
    inf = processor(images=image, text=prompt_text, return_tensors="pt")["input_ids"][0]
    assert torch.equal(ex["input_ids"][0][: len(inf)], inf)


def test_lora_targets_language_model_only():
    model = _lora_model()
    lora_names = [n for n, m in model.named_modules() if m.__class__.__name__ == "Linear" and hasattr(m, "lora_A")]
    assert lora_names, "LoRA가 하나도 붙지 않았다"
    assert not any("visual" in n for n in lora_names), "비전 인코더에 LoRA가 붙었다"
    assert any("q_proj" in n for n in lora_names) and any("down_proj" in n for n in lora_names)
    # 정규식 자체: 비전 MLP는 같은 이름(gate_proj)을 쓰지만 제외돼야 한다
    import re

    assert re.fullmatch(LM_ONLY_TARGET_REGEX, "model.language_model.layers.0.mlp.gate_proj")
    assert not re.fullmatch(LM_ONLY_TARGET_REGEX, "model.visual.blocks.0.mlp.gate_proj")


def test_backward_reaches_only_lora_weights(processor, tmp_path):
    model = _lora_model()
    batch = collate_single([_dataset(processor, tmp_path, 1)[0]])
    loss = model(**batch).loss
    assert torch.isfinite(loss)
    loss.backward()
    with_grad = [n for n, p in model.named_parameters() if p.grad is not None]
    assert with_grad and all("lora_" in n for n in with_grad)
    assert all(not p.requires_grad for n, p in model.named_parameters() if "lora_" not in n)


def test_resume_from_checkpoint_equals_uninterrupted_training(processor, tmp_path):
    ds = _dataset(processor, tmp_path, 4)
    cfg = TrainConfig(epochs=2, grad_accum=2, lr=1e-2, save_steps=2, keep_last=2, seed=7)
    assert total_steps(len(ds), cfg) == 4
    device = torch.device("cpu")
    quiet = lambda *_: None  # noqa: E731

    straight = _lora_model(0)
    run_training(straight, ds, cfg, tmp_path / "ck_straight", device, save=False, log=quiet)

    first_half = _lora_model(0)
    out = tmp_path / "ck_resume"
    run_training(first_half, ds, cfg, out, device, max_steps_this_run=2, save=True, log=quiet)
    assert latest_checkpoint(out).name == "checkpoint-2"

    second_half = _lora_model(0)  # 새 프로세스를 흉내: 같은 초기값에서 시작해 체크포인트로 덮어쓴다
    summary = run_training(second_half, ds, cfg, out, device, save=True, log=quiet)
    assert summary["start_step"] == 2 and summary["end_step"] == 4

    a = {n: p for n, p in straight.named_parameters() if p.requires_grad}
    b = {n: p for n, p in second_half.named_parameters() if p.requires_grad}
    assert a.keys() == b.keys()
    for name in a:
        assert torch.allclose(a[name], b[name], atol=1e-6), f"{name}이 끊김 없는 학습과 다르다"


def test_checkpoint_pruning_and_no_partial_dirs(processor, tmp_path):
    ds = _dataset(processor, tmp_path, 4)
    cfg = TrainConfig(epochs=3, grad_accum=2, save_steps=1, keep_last=2)
    out = tmp_path / "ck"
    run_training(_lora_model(), ds, cfg, out, torch.device("cpu"), save=True, log=lambda *_: None)
    names = sorted(p.name for p in out.iterdir())
    assert names == ["checkpoint-5", "checkpoint-6"], names  # 마지막 2개만, 임시 폴더(.tmp-*) 없음


def test_epoch_order_is_deterministic_and_differs_across_epochs():
    assert epoch_order(10, 1, 0) == epoch_order(10, 1, 0)
    assert epoch_order(10, 1, 0) != epoch_order(10, 1, 1)
    assert sorted(epoch_order(10, 1, 3)) == list(range(10))


def test_lr_schedule_warms_up_then_decays():
    fn = make_lr_lambda(100, 0.1)
    assert fn(0) < fn(9) <= 1.0
    assert fn(10) == pytest.approx(1.0)
    assert fn(50) < fn(10) and fn(99) < 0.01


def test_ft_compact_prompt_is_short(processor):
    text = load_system_instructions(version="ft_compact")
    n = len(processor.tokenizer(text)["input_ids"])
    assert n < 400, f"압축 프롬프트가 {n}토큰이다. 학습 시간을 줄이려는 목적에 어긋난다"
    for label in AltLabel:
        assert label.value in text


def test_class_weights_mean_one_ordered_and_capped():
    from alteye.training.weights import class_weights, sample_weights

    labels = ["적절"] * 100 + ["불충분형"] * 30 + ["중복형"] * 10 + ["파일명형"] * 1
    w = class_weights(labels, power=0.5, cap=100.0)
    assert w["적절"] < w["불충분형"] < w["중복형"] < w["파일명형"]
    sw = sample_weights(labels, power=0.5, cap=100.0)
    assert abs(sum(sw) / len(sw) - 1.0) < 1e-9          # 상한이 걸리지 않으면 평균 1
    assert max(class_weights(labels, power=0.5, cap=2.0).values()) <= 2.0
    assert class_weights(["a", "a", "b", "b"]) == {"a": 1.0, "b": 1.0}


def test_sample_weights_scale_gradient_and_zero_weights_freeze_lora(processor, tmp_path):
    ds = _dataset(processor, tmp_path, 4)
    cfg = TrainConfig(epochs=1, grad_accum=2, lr=1e-2, save_steps=100, seed=3)
    device = torch.device("cpu")
    quiet = lambda *_: None  # noqa: E731

    def trained(weights):
        m = _lora_model(0)
        before = {n: p.detach().clone() for n, p in m.named_parameters() if p.requires_grad}
        run_training(m, ds, cfg, tmp_path / "ck", device, save=False, log=quiet, sample_weights=weights)
        return before, {n: p for n, p in m.named_parameters() if p.requires_grad}

    before, after = trained([0.0] * len(ds))
    assert all(torch.equal(before[n], after[n]) for n in before), "가중치 0이면 LoRA가 변하면 안 된다"
    before, after = trained([1.0] * len(ds))
    assert any(not torch.equal(before[n], after[n]) for n in before)
    with pytest.raises(ValueError):
        run_training(_lora_model(0), ds, cfg, tmp_path / "ck2", device, save=False, log=quiet, sample_weights=[1.0])
