"""exp_02 학습 데이터: (이미지, 문맥, alt) -> 정답 라벨 JSON.

모델은 추론 때와 똑같은 메시지(`build_chat_messages`)를 받고, 정답 `{"label": "<라벨>"}` 토큰에만 손실을 준다
(프롬프트·이미지 토큰은 -100). 근거 문장(rationale)은 데이터에 없으므로 학습하지 않는다.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import torch
from torch.utils.data import Dataset

from alteye.consistency.prompts import build_chat_messages, build_user_prompt
from alteye.data.schema import KoAltQRecord
from alteye.labels.taxonomy import AltLabel, ImageRole
from alteye.preprocessing.image_io import load_rgb_resized, resolve_processed_image_path

IM_END = "<|im_end|>"


def build_target_text(label: AltLabel) -> str:
    return json.dumps({"label": label.value}, ensure_ascii=False)


def build_sft_example(
    processor,
    system_instructions: str,
    record: KoAltQRecord,
    role: ImageRole,
    image,
    include_context: bool = True,
) -> dict[str, torch.Tensor]:
    """한 레코드를 모델 입력 + 라벨 마스크로 만든다. 배치 차원 1을 포함한다."""
    if record.label is None:
        raise ValueError(f"{record.record_id}: 정답 라벨이 없어 학습 예제를 만들 수 없음")
    user_prompt = build_user_prompt(record, role, include_context=include_context)
    messages = build_chat_messages(system_instructions, user_prompt)
    prompt_text = processor.apply_chat_template(messages, add_generation_prompt=True)
    encoded = processor(images=image, text=prompt_text, return_tensors="pt")

    prompt_ids = encoded["input_ids"]
    # 정답 뒤에 <|im_end|>를 붙여 모델이 라벨을 낸 뒤 멈추는 것도 배우게 한다.
    target_ids = processor.tokenizer(
        build_target_text(record.label) + IM_END, add_special_tokens=False, return_tensors="pt"
    )["input_ids"]
    input_ids = torch.cat([prompt_ids, target_ids], dim=1)
    labels = torch.cat([torch.full_like(prompt_ids, -100), target_ids], dim=1)
    return {
        "input_ids": input_ids,
        "attention_mask": torch.ones_like(input_ids),
        "labels": labels,
        "pixel_values": encoded["pixel_values"],
        "image_grid_thw": encoded["image_grid_thw"],
    }


class SFTDataset(Dataset):
    """레코드 목록을 필요할 때 토큰화해서 돌려준다. 이미지는 캐시하지 않는다(메모리 절약)."""

    def __init__(
        self,
        records: Sequence[KoAltQRecord],
        roles: Sequence[ImageRole],
        processor,
        system_instructions: str,
        images_dir: Path | str | None,
        raw_images_dir: Path | str | None = None,
        max_image_side: int | None = 512,
        include_context: bool = True,
    ):
        assert len(records) == len(roles)
        self.records = list(records)
        self.roles = list(roles)
        self.processor = processor
        self.system_instructions = system_instructions
        self.images_dir = Path(images_dir) if images_dir else None
        self.raw_images_dir = Path(raw_images_dir) if raw_images_dir else None
        self.max_image_side = max_image_side
        self.include_context = include_context

    def __len__(self) -> int:
        return len(self.records)

    def _image_path(self, record: KoAltQRecord) -> Path:
        if self.images_dir is not None:
            found = resolve_processed_image_path(record.record_id, self.images_dir)
            if found is not None:
                return found
        if self.raw_images_dir is not None and record.image_file:
            fallback = record.resolve_image_path(self.raw_images_dir)
            if fallback is not None and fallback.exists():
                return fallback
        raise FileNotFoundError(f"{record.record_id}: 이미지를 찾을 수 없음")

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        record = self.records[idx]
        image = load_rgb_resized(self._image_path(record), self.max_image_side)
        return build_sft_example(
            self.processor, self.system_instructions, record, self.roles[idx], image, self.include_context
        )

    def subset(self, indices: Sequence[int]) -> "SFTDataset":
        return SFTDataset(
            [self.records[i] for i in indices], [self.roles[i] for i in indices], self.processor,
            self.system_instructions, self.images_dir, self.raw_images_dir, self.max_image_side, self.include_context,
        )

    def sequence_lengths(self) -> list[int]:
        """전체 토큰 길이(프롬프트+이미지+정답). 너무 긴 예제를 미리 걸러내는 데 쓴다."""
        return [int(self[i]["input_ids"].shape[1]) for i in range(len(self))]


def collate_single(batch: list[dict]) -> dict[str, torch.Tensor]:
    # 학습은 배치 크기 1 + gradient accumulation으로만 돈다(T4 메모리 제약).
    assert len(batch) == 1, "배치 크기는 1만 지원한다"
    return batch[0]
