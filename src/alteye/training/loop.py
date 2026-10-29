"""재개 가능한 학습 루프 (배치 크기 1 + gradient accumulation).

Kaggle 세션이 실행 도중 종료되는 일이 있었으므로(05_experiments.md 2-14) 재개를 1급 기능으로 둔다.
- 재개 지점은 `step`(옵티마이저 스텝 수) 하나로 정해진다. epoch와 epoch 안의 위치는 step에서 계산하고, 섞는 순서는
  (seed, epoch)로 결정되므로 같은 step에서 이어 가면 같은 샘플을 이어서 본다.
- 체크포인트는 임시 폴더에 쓴 뒤 이름을 바꿔서, 저장 도중 죽어도 반쪽짜리 체크포인트가 남지 않는다.
"""

from __future__ import annotations

import math
import random
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.optim.lr_scheduler import LambdaLR


@dataclass
class TrainConfig:
    epochs: int = 2
    grad_accum: int = 8
    lr: float = 2e-4
    warmup_ratio: float = 0.03
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    save_steps: int = 25
    keep_last: int = 2
    seed: int = 42
    use_amp: bool = False  # fp16 autocast + GradScaler. CUDA에서만 켠다(T4는 bf16을 지원하지 않는다)


def steps_per_epoch(n_samples: int, grad_accum: int) -> int:
    return math.ceil(n_samples / grad_accum)


def total_steps(n_samples: int, cfg: TrainConfig) -> int:
    return steps_per_epoch(n_samples, cfg.grad_accum) * cfg.epochs


def epoch_order(n_samples: int, seed: int, epoch: int) -> list[int]:
    order = list(range(n_samples))
    random.Random(seed * 1000 + epoch).shuffle(order)
    return order


def make_lr_lambda(total: int, warmup_ratio: float):
    warmup = max(1, int(total * warmup_ratio))

    def fn(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, total - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    return fn


def _step_of(path: Path) -> int:
    return int(path.name.rsplit("-", 1)[-1])


def list_checkpoints(out_dir: Path) -> list[Path]:
    return sorted((p for p in out_dir.glob("checkpoint-*") if p.is_dir()), key=_step_of)


def latest_checkpoint(out_dir: Path | str) -> Path | None:
    out_dir = Path(out_dir)
    if not out_dir.exists():
        return None
    found = list_checkpoints(out_dir)
    return found[-1] if found else None


def save_checkpoint(model, optimizer, scheduler, scaler, step: int, out_dir: Path | str, keep_last: int) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / f".tmp-checkpoint-{step}"
    final = out_dir / f"checkpoint-{step}"
    if tmp.exists():
        shutil.rmtree(tmp)
    model.save_pretrained(tmp)
    torch.save(
        {
            "step": step,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict() if scaler is not None else None,
        },
        tmp / "trainer_state.pt",
    )
    if final.exists():
        shutil.rmtree(final)
    tmp.rename(final)
    for old in list_checkpoints(out_dir)[:-keep_last]:
        shutil.rmtree(old, ignore_errors=True)
    return final


def load_checkpoint(model, optimizer, scheduler, scaler, ckpt_dir: Path | str) -> int:
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    ckpt_dir = Path(ckpt_dir)
    set_peft_model_state_dict(model, load_file(str(ckpt_dir / "adapter_model.safetensors")))
    state = torch.load(ckpt_dir / "trainer_state.pt", map_location="cpu", weights_only=False)
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    if scaler is not None and state.get("scaler") is not None:
        scaler.load_state_dict(state["scaler"])
    return int(state["step"])


def run_training(
    model,
    dataset,
    cfg: TrainConfig,
    out_dir: Path | str,
    device: torch.device,
    max_steps_this_run: int | None = None,
    save: bool = True,
    resume: bool = True,
    log=print,
    sample_weights: list[float] | None = None,
) -> dict:
    out_dir = Path(out_dir)
    if sample_weights is not None and len(sample_weights) != len(dataset):
        raise ValueError(f"sample_weights 길이 {len(sample_weights)} != 데이터셋 {len(dataset)}")
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise ValueError("학습 가능한 파라미터가 없음(LoRA가 붙지 않았나?)")
    optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    n = len(dataset)
    spe = steps_per_epoch(n, cfg.grad_accum)
    total = total_steps(n, cfg)
    scheduler = LambdaLR(optimizer, make_lr_lambda(total, cfg.warmup_ratio))
    use_amp = cfg.use_amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    start = 0
    if resume:
        ckpt = latest_checkpoint(out_dir)
        if ckpt is not None:
            start = load_checkpoint(model, optimizer, scheduler, scaler, ckpt)
            log(f"[재개] {ckpt.name}에서 step {start}/{total}부터 이어서 학습")
    if start >= total:
        log(f"[완료] 이미 {total}스텝을 모두 학습했음")
        return {"steps_this_run": 0, "start_step": start, "total_steps": total, "mean_sec_per_step": 0.0}

    model.train()
    stop_at = total if max_steps_this_run is None else min(total, start + max_steps_this_run)
    step_times: list[float] = []
    last_saved = start
    for step in range(start, stop_at):
        epoch, w = divmod(step, spe)
        idxs = epoch_order(n, cfg.seed, epoch)[w * cfg.grad_accum : (w + 1) * cfg.grad_accum]
        t0 = time.monotonic()
        loss_sum, counted = 0.0, 0
        for i in idxs:
            batch = {k: v.to(device) for k, v in dataset[i].items()}
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                loss = model(**batch).loss
            if not torch.isfinite(loss):
                log(f"[경고] step {step + 1} 샘플 {i}: loss가 유한하지 않아 건너뜀")
                continue
            scaled = loss * (1.0 if sample_weights is None else sample_weights[i]) / len(idxs)
            (scaler.scale(scaled) if scaler is not None else scaled).backward()
            loss_sum += float(loss.item())
            counted += 1
        if counted:
            if scaler is not None:
                scaler.unscale_(optimizer)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm))
            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
        else:
            grad_norm = float("nan")
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)

        dt = time.monotonic() - t0
        step_times.append(dt)
        mean_dt = sum(step_times) / len(step_times)
        eta_h = mean_dt * (total - (step + 1)) / 3600
        vram = f" | VRAM 최대 {torch.cuda.max_memory_allocated() / 2**30:.1f}GiB" if device.type == "cuda" else ""
        log(
            f"[step {step + 1}/{total}] epoch {epoch + 1} loss {loss_sum / max(counted, 1):.4f} "
            f"lr {scheduler.get_last_lr()[0]:.2e} gn {grad_norm:.2f} | {dt:.1f}s/step (평균 {mean_dt:.1f}s) "
            f"| 남은 시간 약 {eta_h:.2f}h{vram}"
        )
        if save and (step + 1) % cfg.save_steps == 0:
            save_checkpoint(model, optimizer, scheduler, scaler, step + 1, out_dir, cfg.keep_last)
            last_saved = step + 1
    if save and stop_at > last_saved:
        save_checkpoint(model, optimizer, scheduler, scaler, stop_at, out_dir, cfg.keep_last)
    return {
        "steps_this_run": stop_at - start,
        "start_step": start,
        "end_step": stop_at,
        "total_steps": total,
        "mean_sec_per_step": sum(step_times) / len(step_times) if step_times else 0.0,
    }
