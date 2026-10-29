"""AltEye API 서버 실행.

    # 모델 없이 배선만 확인(판정은 무작위 더미, 근거에 [더미] 표시)
    python scripts/serve.py --backend dummy

    # 실제 모델(CUDA GPU 필요, 4bit 7B 약 9.5GiB): 어댑터는 Kaggle Output에서 받은 checkpoint-470 폴더
    python scripts/serve.py --backend hf --adapter-path path/to/checkpoint-470

문서: docs/09_deployment.md
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import uvicorn  # noqa: E402

from alteye.service.app import create_app  # noqa: E402
from alteye.service.engine import JudgeEngine  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["dummy", "hf"], default="dummy")
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--adapter-path", help="LoRA 어댑터 폴더(adapter_config.json, adapter_model.safetensors). hf 백엔드에서 필수")
    ap.add_argument("--model-tag", help="응답의 model 필드. 기본값은 어댑터 폴더 기준으로 자동")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--rules", nargs="*", default=[], help="후처리 규칙(empty_alt, filename_ext). 기본은 없음: 모델 출력을 그대로 돌려준다")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    return ap


def build_engine(args) -> JudgeEngine:
    if args.backend == "dummy":
        from alteye.models.dummy import RandomJudge

        return JudgeEngine(lambda images_dir: RandomJudge(seed=0), model_tag=args.model_tag or "dummy", rules=args.rules)

    if not args.adapter_path:
        sys.exit("--backend hf에는 --adapter-path가 필요합니다(파인튜닝한 모델만 서비스 대상. 제로샷은 binary F1 0.48로 상수 예측기 수준).")
    import torch

    from alteye.models.hf_backend import HFVLMJudge

    def factory(images_dir):
        # 학습(exp_02/03)과 같은 입력: ft_compact 프롬프트, 긴 변 512px, 4bit nf4. 출력이 라벨 JSON 하나라 24토큰이면 충분하다.
        return HFVLMJudge(
            model_name=args.model,
            images_dir=images_dir,
            raw_images_dir=None,
            include_context=True,
            prompt_version="ft_compact",
            adapter_path=args.adapter_path,
            device=args.device,
            dtype=torch.float16,
            max_new_tokens=24,
            load_in_4bit=True,
            max_image_side=512,
        )

    tag = args.model_tag or f"qwen2.5-vl-7b+lora({Path(args.adapter_path).parent.name or Path(args.adapter_path).name})"
    return JudgeEngine(factory, model_tag=tag, rules=args.rules)


def main() -> None:
    args = build_parser().parse_args()
    engine = build_engine(args)
    uvicorn.run(create_app(engine), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
