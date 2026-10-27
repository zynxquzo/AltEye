"""제로샷 베이스라인 평가 스크립트 (자리 표시).

목적: 아직 모델을 선정하지 않았으므로, --backend 플래그로 판정기를
바꿔 끼울 수 있게 해서 데이터/모델이 준비되는 대로 바로 벤치마크를
돌릴 수 있게 한다.

사용 예 (더미 데이터로 배선 확인):
    python scripts/eval_zeroshot.py --backend dummy --n-dummy 20

실제 데이터 준비 후:
    python scripts/eval_zeroshot.py --backend ollama --model qwen2-vl \
        --metadata data/raw/metadata.jsonl --labels data/raw/labels.csv

재개(resume): --output 파일이 이미 있으면, 거기 있는 record_id는 건너뛰고
나머지만 이어서 처리해 같은 파일에 추가한다. OOM이나 세션 종료로 중간에
끊겨도 같은 커맨드를 다시 실행하면 된다. 처음부터 다시 돌리려면
--overwrite를 붙인다. 채점은 기존 예측 + 이번 실행 예측을 합쳐서 한다.

레코드별 실패 처리: 한 레코드가 재시도까지 다 실패해도(예: HFVLMJudge의
OOM 재시도 사다리가 floor 밑으로 내려가 포기한 경우) 스크립트 전체가
죽지 않는다. 해당 레코드를 실패로 기록(`--output`이 있으면
`<output>.failures.jsonl`에 record_id+에러 메시지)하고 다음 레코드로
계속 진행한다. 실패한 레코드는 `predictions`에 안 들어가므로 다음 재개
실행에서 다시 시도된다(2026-09-26: 520건 중간의 특정 레코드가 반복
OOM으로 실패할 때마다 사람이 재실행해줘야 하는 문제를 막기 위해 추가).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from alteye.consistency.base import ConsistencyJudge
from alteye.data.loader import KoAltQDataset
from alteye.labels.taxonomy import AltLabel
from alteye.metrics.scoring import competition_score
from alteye.models.dummy import RandomJudge
from alteye.role_classifier.heuristic import HeuristicRoleClassifier


def build_judge(args: argparse.Namespace) -> ConsistencyJudge:
    if args.backend == "dummy":
        return RandomJudge(seed=args.seed)
    if args.backend == "ollama":
        if not args.model:
            sys.exit("--backend ollama 사용 시 --model 필수")
        # 백엔드 의존성(ollama / torch+transformers)은 선택된 것만 import한다.
        # Kaggle에는 ollama 패키지가 없어 전부 top-level import하면 hf 실행도 실패한다.
        from alteye.models.ollama_backend import OllamaVLMJudge

        return OllamaVLMJudge(
            model_name=args.model,
            host=args.host,
            images_dir=args.processed_images_dir,
            raw_images_dir=args.raw_images_dir,
            include_context=not args.no_context,
        )
    if args.backend == "hf":
        if not args.model:
            sys.exit("--backend hf 사용 시 --model 필수 (예: NCSOFT/VARCO-VISION-2.0-1.7B)")
        import torch

        from alteye.models.hf_backend import HFVLMJudge

        return HFVLMJudge(
            model_name=args.model,
            images_dir=args.processed_images_dir,
            raw_images_dir=args.raw_images_dir,
            include_context=not args.no_context,
            empty_alt_hint=args.empty_alt_hint,
            prompt_version=args.prompt_version,
            adapter_path=args.adapter_path,
            max_new_tokens=args.max_new_tokens,
            device=args.device,
            dtype=torch.float16 if args.device.startswith("cuda") else torch.float32,
            load_in_4bit=args.load_in_4bit,
            max_image_side=args.max_image_side or None,
            raw_response_log=args.raw_response_log,
            debug_image_dir=args.debug_image_dir,
        )
    raise ValueError(f"알 수 없는 backend: {args.backend}")


def load_done_predictions(path: Path) -> dict[str, AltLabel]:
    """이전 실행이 남긴 --output JSONL에서 record_id -> 예측 라벨을 읽는다.

    프로세스가 쓰기 도중 죽으면 마지막 줄이 잘려 있을 수 있다. 파싱이
    안 되는 줄은 버린다. 그 레코드는 미처리로 간주되어 다시 처리된다.
    """
    done: dict[str, AltLabel] = {}
    if not path.exists():
        return done
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            try:
                row = json.loads(line)
                done[row["record_id"]] = AltLabel(row["label"])
            except (json.JSONDecodeError, KeyError, ValueError):
                continue
    return done


def open_for_append(path: Path):
    """잘린 마지막 줄 뒤에 새 줄이 이어 붙지 않도록, 파일이 개행으로
    끝나지 않으면 개행을 먼저 넣고 append 모드로 연다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > 0:
        with open(path, "rb") as f:
            f.seek(-1, 2)
            needs_newline = f.read(1) != b"\n"
        if needs_newline:
            with open(path, "ab") as f:
                f.write(b"\n")
    return open(path, "a", encoding="utf-8")


def resource_line() -> str:
    """호스트 RAM과 GPU 메모리 사용량 한 줄. 세션이 메시지 없이 죽을 때 마지막 [MEM] 줄이 단서가 된다.

    2026-10-08: Kaggle 노트북 세션이 실행 도중 메시지 없이 3번 종료됐다. 호스트 RAM 부족(커널 강제 종료)인지,
    GPU 메모리인지, 플랫폼 쪽 문제인지 구분하려고 추가했다. psutil/torch가 없으면 있는 것만 출력한다.
    """
    parts = []
    try:
        import psutil

        vm = psutil.virtual_memory()
        rss = psutil.Process().memory_info().rss / 2**30
        parts.append(f"rss={rss:.1f}GiB ram_avail={vm.available / 2**30:.1f}/{vm.total / 2**30:.1f}GiB")
    except Exception:  # noqa: BLE001
        pass
    try:
        import torch

        if torch.cuda.is_available():
            parts.append(
                f"gpu_alloc={torch.cuda.memory_allocated() / 2**30:.1f}GiB "
                f"gpu_reserved={torch.cuda.memory_reserved() / 2**30:.1f}GiB"
            )
    except Exception:  # noqa: BLE001
        pass
    return " ".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description="AltEye 제로샷 베이스라인 평가")
    parser.add_argument("--backend", choices=["dummy", "ollama", "hf"], default="dummy")
    parser.add_argument(
        "--model", help="모델 이름 (ollama: alteye-qwen25vl / hf: NCSOFT/VARCO-VISION-2.0-1.7B 등)"
    )
    parser.add_argument("--host", default="http://localhost:11434", help="ollama backend 전용")
    parser.add_argument("--metadata", help="KoAltQ metadata.jsonl 경로 (문맥 필드 포함 원본)")
    parser.add_argument("--labels", help="KoAltQ labels.csv 경로 (선택)")
    parser.add_argument(
        "--processed-images-dir",
        help="3단계 전처리 산출물 이미지 디렉토리 (data/processed/<split>/images)",
    )
    parser.add_argument(
        "--raw-images-dir",
        help="processed-images-dir에서 못 찾을 때 쓸 원본 이미지 디렉토리 (data/raw/<split>/images)",
    )
    parser.add_argument(
        "--no-context",
        action="store_true",
        help="exp_01: heading_path/page_title을 프롬프트에서 제외 (문맥 ablation)",
    )
    parser.add_argument(
        "--empty-alt-hint",
        action="store_true",
        help="hf backend 전용(8단계 imp_01): alt가 빈 문자열인 레코드에 \"의도적으로 비운 alt\"라는 설명을 프롬프트에 덧붙인다",
    )
    parser.add_argument(
        "--prompt-version",
        choices=["v0.8", "v1.1", "ft_compact"],
        default="v0.8",
        help="hf backend 전용(8단계 imp_04): 시스템 프롬프트 버전. v0.8은 exp_00/01이 쓴 기본값, v1.1은 가이드라인 v0.9~v1.1 변경분을 반영한 프롬프트, ft_compact는 파인튜닝(exp_02)용 압축 프롬프트",
    )
    parser.add_argument(
        "--adapter-path",
        help="hf backend 전용(exp_02): 학습한 LoRA 어댑터 디렉터리. 4bit 베이스 위에 얹어 추론한다",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=200,
        help="hf backend 전용: 생성 토큰 상한. 파인튜닝 모델은 JSON 라벨만 내므로 24면 충분하다",
    )
    parser.add_argument("--device", default="cpu", help="hf backend 전용 (예: cuda:0, Colab GPU)")
    parser.add_argument(
        "--load-in-4bit",
        action="store_true",
        help="hf backend 전용: bitsandbytes 4bit 양자화 로드 (GPU VRAM 절약, configs/qlora.yaml과 동일 원칙)",
    )
    parser.add_argument(
        "--max-image-side",
        type=int,
        default=768,
        help="hf backend 전용: 이미지 긴 변 상한(px, 종횡비 보존). configs/model.yaml "
        "max_image_side와 같은 값. 0이면 제한 없음(T4에서 대형 이미지 OOM 위험)",
    )
    parser.add_argument(
        "--raw-response-log",
        help="hf backend 전용: 모델의 원본 응답 텍스트를 record_id별로 JSONL에 남긴다"
        "(파싱 결과가 아니라 실제로 모델이 뭐라고 답했는지 확인용, 디버깅 목적)",
    )
    parser.add_argument(
        "--debug-image-dir",
        help="hf backend 전용: 리사이즈 후 실제로 모델에 들어가는 이미지를 이 디렉토리에 저장"
        "(눈으로 직접 확인용, 디버깅 목적. OOM 재시도 이미지는 _retry<px> 접미사)",
    )
    parser.add_argument(
        "--reload-every",
        type=int,
        default=0,
        help="hf+cuda backend 전용: N건마다 모델을 메모리에서 내렸다가 새로 로드해 "
        "CUDA 예약 메모리 파편화를 원점으로 되돌린다. 0이면 비활성화(기본값)",
    )
    parser.add_argument("--n-dummy", type=int, default=20, help="더미 데이터 개수")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--output",
        help="예측 결과 JSONL 저장 경로 (선택). 이미 있으면 처리된 record_id를 건너뛰고 이어서 추가",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="--output 파일이 있어도 재개하지 않고 처음부터 새로 쓴다",
    )
    args = parser.parse_args()

    if args.metadata:
        dataset = KoAltQDataset.from_files(args.metadata, args.labels)
    else:
        print("[경고] --metadata 미지정: 더미 데이터로 파이프라인만 검증합니다.", file=sys.stderr)
        dataset = KoAltQDataset.dummy(args.n_dummy)

    records = list(dataset)

    # 재개: --output에 이미 있는 record_id는 건너뛴다(모델 로드 전에 확인해서,
    # 전부 끝난 경우 모델을 불필요하게 로드하지 않게 한다).
    out_path = Path(args.output) if args.output else None
    predictions: dict[str, AltLabel] = {}
    if out_path and out_path.exists() and not args.overwrite:
        record_ids = {r.record_id for r in records}
        predictions = {
            rid: label
            for rid, label in load_done_predictions(out_path).items()
            if rid in record_ids
        }
        print(
            f"[재개] {out_path}에서 처리 완료 {len(predictions)}/{len(records)}건 확인, 건너뜀",
            file=sys.stderr,
        )
    todo = [(i, r) for i, r in enumerate(records, start=1) if r.record_id not in predictions]

    if todo:
        role_classifier = HeuristicRoleClassifier()
        judge = build_judge(args)
        roles = role_classifier.predict_batch([r for _, r in todo])

        # VLM 백엔드(ollama/hf)는 레코드당 수십 초 이상 걸릴 수 있어(CPU-only
        # 환경에서 특히), 레코드마다 진행 상황을 즉시 출력하고 결과를 바로
        # 파일에 흘려 써서 중간에 끊겨도 지금까지의 결과가 남게 한다.
        if out_path:
            out_file = (
                open(out_path, "w", encoding="utf-8")
                if args.overwrite
                else open_for_append(out_path)
            )
        else:
            out_file = None
        failures_path = out_path.with_name(out_path.name + ".failures.jsonl") if out_path else None
        failure_count = 0
        processed_since_reload = 0
        try:
            for (i, record), role in zip(todo, roles):
                if (
                    args.reload_every > 0
                    and processed_since_reload >= args.reload_every
                    and args.backend == "hf"
                    and args.device.startswith("cuda")
                ):
                    print(
                        f"[RELOAD] {processed_since_reload}건 처리, 모델을 내렸다가 다시 로드합니다",
                        file=sys.stderr,
                    )
                    judge.close()
                    judge = build_judge(args)
                    processed_since_reload = 0
                    print(f"[MEM] 재로드 직후 {resource_line()}", file=sys.stderr)

                t0 = time.monotonic()
                try:
                    result = judge.judge(record, role)
                except Exception as e:  # noqa: BLE001 - 레코드 하나의 실패로 520건 전체를 죽이지 않는다
                    failure_count += 1
                    print(f"[FAIL] {record.record_id}: {e}", file=sys.stderr)
                    if failures_path:
                        with open(failures_path, "a", encoding="utf-8") as ff:
                            ff.write(
                                json.dumps(
                                    {"record_id": record.record_id, "error": str(e)},
                                    ensure_ascii=False,
                                )
                                + "\n"
                            )
                    # 실패한 레코드가 남긴 상태(예: OOM 재시도 사다리 도중)를 다음
                    # 레코드로 넘기지 않도록, hf+cuda면 모델을 통째로 새로 로드한다.
                    if args.backend == "hf" and args.device.startswith("cuda"):
                        print(f"[RELOAD] {record.record_id} 실패 후 모델을 다시 로드합니다", file=sys.stderr)
                        judge.close()
                        judge = build_judge(args)
                        processed_since_reload = 0
                    continue
                elapsed = time.monotonic() - t0
                processed_since_reload += 1
                predictions[record.record_id] = result.label
                print(
                    f"[{i}/{len(records)}] {record.record_id} -> {result.label.value} "
                    f"({elapsed:.1f}s)",
                    file=sys.stderr,
                )
                if args.backend == "hf" and len(predictions) % 10 == 0:
                    print(f"[MEM] {len(predictions)}건째 {resource_line()}", file=sys.stderr)
                if out_file:
                    out_file.write(
                        json.dumps(
                            {
                                "record_id": record.record_id,
                                "label": result.label.value,
                                "rationale": result.rationale,
                                "elapsed_sec": round(elapsed, 1),
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    out_file.flush()
            if failure_count:
                print(
                    f"[요약] {failure_count}건 실패 (건너뜀). 상세: {failures_path}",
                    file=sys.stderr,
                )
        finally:
            if out_file:
                out_file.close()
            if args.backend == "hf" and args.device.startswith("cuda"):
                import torch

                # OOM 스모크 테스트 판정용: T4 전체 용량(14.56GiB) 대비 여유를 본다.
                peak = torch.cuda.max_memory_allocated() / 2**30
                print(f"[VRAM] 이번 실행 최대 할당량 {peak:.2f}GiB", file=sys.stderr)

    labeled = [
        (r.label, predictions[r.record_id])
        for r in records
        if r.label is not None and r.record_id in predictions
    ]
    if not labeled:
        print("정답 라벨이 없어 점수를 계산할 수 없습니다 (예측만 수행됨).")
        return

    y_true = [t for t, _ in labeled]
    y_pred = [p for _, p in labeled]
    scores = competition_score(y_true, y_pred)
    print(json.dumps(scores, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
