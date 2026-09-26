"""제로샷 베이스라인 평가 스크립트 (자리 표시).

목적: 아직 모델을 선정하지 않았으므로, --backend 플래그로 판정기를
바꿔 끼울 수 있게 해서 데이터/모델이 준비되는 대로 바로 벤치마크를
돌릴 수 있게 한다.

사용 예 (더미 데이터로 배선 확인):
    python scripts/eval_zeroshot.py --backend dummy --n-dummy 20

실제 데이터 준비 후:
    python scripts/eval_zeroshot.py --backend ollama --model qwen2-vl \
        --metadata data/raw/metadata.jsonl --labels data/raw/labels.csv
"""

from __future__ import annotations

import argparse
import json
import sys
import time

from alteye.consistency.base import ConsistencyJudge
from alteye.data.loader import KoAltQDataset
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
            device=args.device,
            dtype=torch.float16 if args.device.startswith("cuda") else torch.float32,
            load_in_4bit=args.load_in_4bit,
        )
    raise ValueError(f"알 수 없는 backend: {args.backend}")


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
    parser.add_argument("--device", default="cpu", help="hf backend 전용 (예: cuda:0, Colab GPU)")
    parser.add_argument(
        "--load-in-4bit",
        action="store_true",
        help="hf backend 전용: bitsandbytes 4bit 양자화 로드 (GPU VRAM 절약, configs/qlora.yaml과 동일 원칙)",
    )
    parser.add_argument("--n-dummy", type=int, default=20, help="더미 데이터 개수")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", help="예측 결과 JSONL 저장 경로 (선택)")
    args = parser.parse_args()

    if args.metadata:
        dataset = KoAltQDataset.from_files(args.metadata, args.labels)
    else:
        print("[경고] --metadata 미지정: 더미 데이터로 파이프라인만 검증합니다.", file=sys.stderr)
        dataset = KoAltQDataset.dummy(args.n_dummy)

    records = list(dataset)
    role_classifier = HeuristicRoleClassifier()
    judge = build_judge(args)
    roles = role_classifier.predict_batch(records)

    # VLM 백엔드(ollama/hf)는 레코드당 수십 초 이상 걸릴 수 있어(CPU-only
    # 환경에서 특히), 레코드마다 진행 상황을 즉시 출력하고 결과를 바로
    # 파일에 흘려 써서 중간에 끊겨도 지금까지의 결과가 남게 한다.
    out_file = open(args.output, "w", encoding="utf-8") if args.output else None
    results = []
    try:
        for i, (record, role) in enumerate(zip(records, roles), start=1):
            t0 = time.monotonic()
            result = judge.judge(record, role)
            elapsed = time.monotonic() - t0
            results.append(result)
            print(
                f"[{i}/{len(records)}] {record.record_id} -> {result.label.value} "
                f"({elapsed:.1f}s)",
                file=sys.stderr,
            )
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
    finally:
        if out_file:
            out_file.close()

    labeled = [(r, res) for r, res in zip(records, results) if r.label is not None]
    if not labeled:
        print("정답 라벨이 없어 점수를 계산할 수 없습니다 (예측만 수행됨).")
        return

    y_true = [r.label for r, _ in labeled]
    y_pred = [res.label for _, res in labeled]
    scores = competition_score(y_true, y_pred)
    print(json.dumps(scores, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
