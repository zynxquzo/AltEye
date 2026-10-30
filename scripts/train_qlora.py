"""exp_02: Qwen2.5-VL-7B-Instruct QLoRA 파인튜닝 (Kaggle T4 전용, 재개 가능).

사용 예 (Kaggle):
    # 1) 벤치마크: 몇 스텝만 돌려 step당 시간과 VRAM을 잰다 (체크포인트를 쓰지 않는다)
    python scripts/train_qlora.py --benchmark ...
    # 2) 학습: 한 번에 N스텝씩 돌리고 끝낸다. 같은 커맨드를 다시 실행하면 최근 체크포인트에서 이어 간다
    python scripts/train_qlora.py --max-steps-this-run 60 ...

기본은 train split(고정 val 520건을 뺀 1,880건)만 학습에 쓴다. val은 학습·체크포인트 선택·하이퍼파라미터 선택에 쓰지 않고,
학습이 끝난 뒤 `eval_zeroshot.py --adapter-path`로 한 번만 채점한다(val 누수 방지).

exp_04처럼 설정의 `data.train_splits`에 val을 넣으면 라벨이 있는 2,400건 전체로 학습한다. 이 경우 val은 더 이상 평가에 쓸 수 없고
(학습에 포함됨), 하이퍼파라미터는 val로 검증을 마친 exp_03 설정을 그대로 쓴다.
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402
import yaml  # noqa: E402
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig  # noqa: E402

from alteye.consistency.prompts import load_system_instructions  # noqa: E402
from alteye.data.loader import load_records  # noqa: E402
from alteye.role_classifier.heuristic import HeuristicRoleClassifier  # noqa: E402
from alteye.training.data import SFTDataset, collate_single  # noqa: E402
from alteye.training.loop import TrainConfig, run_training, steps_per_epoch  # noqa: E402
from alteye.training.lora import make_lora_config  # noqa: E402
from alteye.training.weights import class_weights, sample_weights  # noqa: E402


def load_train_records(processed_path: str, raw_path: str, splits=("train",)):
    split_by_id = {}
    with open(processed_path, encoding="utf-8-sig") as f:
        for line in f:
            row = json.loads(line)
            split_by_id[row["record_id"]] = row["split"]
    records = [r for r in load_records(raw_path) if split_by_id.get(r.record_id) in set(splits)]
    if any(r.label is None for r in records):
        sys.exit("라벨 없는 train 레코드가 있음 — 데이터 확인")
    return records


def filter_by_length(dataset: SFTDataset, max_seq_len: int, manifest_path: Path, settings: dict) -> SFTDataset:
    """너무 긴 예제를 한 번만 걸러내고 목록을 저장한다. 재개할 때 같은 목록을 써야 학습 순서가 이어진다."""
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["settings"] != settings:
            sys.exit(f"{manifest_path}의 설정이 현재와 다르다: {manifest['settings']} vs {settings}. 새 --out-dir로 시작하거나 설정을 맞출 것")
        keep = set(manifest["kept_ids"])
        print(f"[manifest] {manifest_path} 재사용: {len(keep)}건 사용, {len(manifest['dropped_ids'])}건 제외")
    else:
        t0 = time.monotonic()
        lengths = dataset.sequence_lengths()
        keep = {r.record_id for r, n in zip(dataset.records, lengths) if n <= max_seq_len}
        dropped = [r.record_id for r in dataset.records if r.record_id not in keep]
        ls = sorted(lengths)
        print(
            f"[길이] {len(lengths)}건 토큰화 {time.monotonic() - t0:.0f}초: 평균 {sum(ls) / len(ls):.0f}, "
            f"중앙값 {ls[len(ls) // 2]}, p95 {ls[int(len(ls) * 0.95)]}, 최대 {ls[-1]} | {max_seq_len}토큰 초과 {len(dropped)}건 제외"
        )
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(
            json.dumps({"settings": settings, "kept_ids": sorted(keep), "dropped_ids": dropped, "lengths": dict(zip((r.record_id for r in dataset.records), lengths))}, ensure_ascii=False),
            encoding="utf-8",
        )
    idx = [i for i, r in enumerate(dataset.records) if r.record_id in keep]
    dataset.records = [dataset.records[i] for i in idx]
    dataset.roles = [dataset.roles[i] for i in idx]
    return dataset


def build_model(cfg: dict, base_model: str):
    bnb = BitsAndBytesConfig(
        load_in_4bit=cfg["quantization"]["load_in_4bit"],
        bnb_4bit_compute_dtype=getattr(torch, cfg["quantization"]["bnb_4bit_compute_dtype"]),
        bnb_4bit_quant_type=cfg["quantization"]["bnb_4bit_quant_type"],
    )
    model = AutoModelForImageTextToText.from_pretrained(
        base_model, quantization_config=bnb, device_map="cuda:0", torch_dtype=torch.float16
    )
    model.config.use_cache = False
    # prepare_model_for_kbit_training은 임베딩·lm_head까지 fp32로 올려 T4 메모리를 더 쓰므로 쓰지 않고,
    # 필요한 두 가지(체크포인팅, 입력 grad)만 직접 켠다.
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    from peft import get_peft_model

    model = get_peft_model(model, make_lora_config(cfg["lora"]))
    # GradScaler는 fp32 파라미터의 grad만 unscale할 수 있다(fp16이면 "Attempting to unscale FP16 gradients" 오류).
    # peft가 어댑터를 fp32로 올리지만, 버전에 따라 달라질 수 있어 학습 첫 스텝에서 죽지 않도록 확실히 해 둔다.
    for p in model.parameters():
        if p.requires_grad and p.dtype != torch.float32:
            p.data = p.data.float()
    model.print_trainable_parameters()
    return model


def benchmark(model, dataset: SFTDataset, tcfg: TrainConfig, steps: int, device) -> None:
    """무작위 표본으로 step당 시간을, 가장 긴 예제로 최대 VRAM을 잰다. 체크포인트는 쓰지 않는다."""
    n = len(dataset)
    rng = random.Random(0)
    sample_idx = rng.sample(range(n), min(n, steps * tcfg.grad_accum))
    sub = dataset.subset(sample_idx)
    bench_cfg = TrainConfig(**{**tcfg.__dict__, "epochs": 1})
    torch.cuda.reset_peak_memory_stats()
    summary = run_training(model, sub, bench_cfg, "/tmp/_bench_unused", device, max_steps_this_run=steps, save=False, resume=False)
    per_sample = summary["mean_sec_per_step"] / tcfg.grad_accum
    # 가장 긴 예제 몇 개로 최악의 VRAM을 잰다(학습 한 스텝처럼 forward+backward)
    lengths = dataset.sequence_lengths()
    longest = sorted(range(n), key=lambda i: -lengths[i])[:4]
    model.train()
    for i in longest:
        batch = {k: v.to(device) for k, v in dataset[i].items()}
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            loss = model(**batch).loss
        loss.backward()
        model.zero_grad(set_to_none=True)
    peak = torch.cuda.max_memory_allocated() / 2**30
    total_mem = torch.cuda.get_device_properties(0).total_memory / 2**30
    print("\n===== 벤치마크 결과 =====")
    print(f"샘플당 평균 {per_sample:.2f}초 (step당 {summary['mean_sec_per_step']:.1f}초, 무작위 {len(sample_idx)}건)")
    print(f"최대 VRAM {peak:.1f}GiB / {total_mem:.1f}GiB (가장 긴 예제 {lengths[longest[0]]}토큰 포함)")
    spe = steps_per_epoch(n, tcfg.grad_accum)
    for ep in (1, 2, 3):
        print(f"  {ep} epoch ({spe * ep} step): 약 {per_sample * n * ep / 3600:.1f}시간")
    print("메모리가 빠듯하면(80% 이상) max_seq_len이나 max_image_side를 줄이고, 시간이 예산을 넘으면 epoch를 줄인다.")


REPO_ROOT = Path(__file__).resolve().parents[1]


def build_parser() -> argparse.ArgumentParser:
    # 기본 경로는 현재 작업 디렉터리가 아니라 이 스크립트가 있는 리포 기준이다. Kaggle 노트북은 /kaggle/working에서
    # `!python {REPO_DIR}/scripts/train_qlora.py`로 실행하므로 'configs/...' 같은 상대 경로는 못 찾는다(2026-10-28 실제로 실패).
    p = argparse.ArgumentParser(description="exp_02 QLoRA 학습")
    p.add_argument("--config", default=str(REPO_ROOT / "configs" / "qlora.yaml"))
    p.add_argument("--model-config", default=str(REPO_ROOT / "configs" / "model.yaml"))
    p.add_argument("--processed-records", required=True)
    p.add_argument("--raw-records", required=True)
    p.add_argument("--images-dir", required=True, help="3단계 전처리 이미지 디렉터리")
    p.add_argument("--raw-images-dir")
    p.add_argument("--out-dir", help="기본값: config의 training.output_dir")
    p.add_argument("--epochs", type=int, help="config의 num_train_epochs를 덮어쓴다")
    p.add_argument("--max-steps-this-run", type=int, help="이번 실행에서 이 스텝 수만 학습하고 체크포인트를 저장한 뒤 끝낸다")
    p.add_argument("--benchmark", action="store_true", help="학습하지 않고 step당 시간·VRAM만 잰다")
    p.add_argument("--benchmark-steps", type=int, default=5)
    p.add_argument("--no-resume", action="store_true")
    return p


def main() -> None:
    args = build_parser().parse_args()

    if not torch.cuda.is_available():
        sys.exit("CUDA GPU가 필요하다(Kaggle T4). 로컬 CPU에서는 tests/test_training_tiny.py로 코드만 검증한다.")
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    base_model = yaml.safe_load(open(args.model_config, encoding="utf-8"))["base_model"]
    t = cfg["training"]
    d = cfg["data"]
    out_dir = Path(args.out_dir or t["output_dir"])
    tcfg = TrainConfig(
        epochs=args.epochs or t["num_train_epochs"], grad_accum=t["gradient_accumulation_steps"], lr=t["learning_rate"],
        warmup_ratio=t["warmup_ratio"], weight_decay=t["weight_decay"], max_grad_norm=t["max_grad_norm"],
        save_steps=t["save_steps"], keep_last=t["save_total_limit"], seed=t["seed"], use_amp=True,
    )
    assert t["per_device_train_batch_size"] == 1, "배치 크기는 1만 지원한다(T4 메모리)"

    train_splits = tuple(d.get("train_splits", ["train"]))
    records = load_train_records(args.processed_records, args.raw_records, train_splits)
    print(f"[데이터] 학습에 쓰는 split: {list(train_splits)} -> {len(records)}건")
    roles = HeuristicRoleClassifier().predict_batch(records)
    processor = AutoProcessor.from_pretrained(base_model)
    dataset = SFTDataset(
        records, roles, processor, load_system_instructions(version=d["system_prompt_version"]),
        images_dir=args.images_dir, raw_images_dir=args.raw_images_dir, max_image_side=d["max_image_side"],
    )
    settings = {"system_prompt_version": d["system_prompt_version"], "max_image_side": d["max_image_side"], "max_seq_len": d["max_seq_len"], "n_records": len(records), "train_splits": list(train_splits)}
    dataset = filter_by_length(dataset, d["max_seq_len"], out_dir / "train_manifest.json", settings)
    print(f"[데이터] 학습 {len(dataset)}건, epoch {tcfg.epochs}, grad_accum {tcfg.grad_accum} -> 총 {steps_per_epoch(len(dataset), tcfg.grad_accum) * tcfg.epochs}스텝")

    weights = None
    if t.get("class_weighted_loss", False):
        labels = [r.label.value for r in dataset.records]
        power, cap = t.get("class_weight_power", 0.5), t.get("class_weight_cap", 5.0)
        table = class_weights(labels, power, cap)
        counts = collections.Counter(labels)
        print(f"[클래스 가중 손실] power {power}, cap {cap}")
        for c, w in sorted(table.items(), key=lambda kv: -counts[kv[0]]):
            print(f"  {c}: {counts[c]}건 -> 가중치 {w:.2f}")
        weights = sample_weights(labels, power, cap)

    model = build_model(cfg, base_model)
    device = torch.device("cuda:0")
    if args.benchmark:
        benchmark(model, dataset, tcfg, args.benchmark_steps, device)
        return
    summary = run_training(
        model, dataset, tcfg, out_dir, device, max_steps_this_run=args.max_steps_this_run, save=True, resume=not args.no_resume,
        sample_weights=weights,
    )
    print("\n[요약]", json.dumps(summary, ensure_ascii=False))
    if summary.get("end_step") == summary["total_steps"]:
        print("학습 완료. 어댑터 위치:", out_dir / f"checkpoint-{summary['end_step']}")
    else:
        print(f"아직 {summary['total_steps'] - summary['end_step']}스텝 남음. 같은 커맨드를 다시 실행하면 이어서 학습한다.")


if __name__ == "__main__":
    main()
