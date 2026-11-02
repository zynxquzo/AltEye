"""제출용 모델자료 zip을 만든다: 어댑터 여러 개 + 실행에 필요한 코드·설정 + 실행 매뉴얼 + 제출 CSV.

    python scripts/build_model_zip.py --adapters exp03=checkpoints/exp03_checkpoint-470 \
        exp04=checkpoints/exp04_checkpoint-600 exp05=checkpoints/exp05_checkpoint-600

코드와 설정은 git에 추적되는 파일 중 src/, scripts/, configs/, requirements.txt, pyproject.toml만 넣는다(데이터·결과·문서·테스트는 제외).
어댑터는 이름별로 adapter_<이름>/ 아래에 adapter_config.json, adapter_model.safetensors 두 파일만 넣고 sha256을 CHECKSUMS.txt에 적는다.
최종 제출 CSV와 앙상블 구성원 CSV(experiments/test_submission/)는 결과 대조용으로 results/에 넣는다.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANUAL = ROOT / "docs" / "report" / "모델_실행_매뉴얼.md"
OUT = ROOT / "submission" / "AltEye_모델자료.zip"
TOP = "AltEye_모델자료"
CODE_PREFIXES = ("src/", "scripts/", "configs/")
CODE_FILES = ("requirements.txt", "pyproject.toml")
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")
RESULT_CSVS = (
    "submission_ensemble_exp03_04_05.csv",
    "submission_exp03_imp08.csv",
    "submission_exp04_imp08.csv",
    "submission_exp05_imp08.csv",
)


def tracked_files() -> list[str]:
    out = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True).stdout
    names = [n for n in out.decode("utf-8").split("\0") if n]
    return [n for n in names if n.startswith(CODE_PREFIXES) or n in CODE_FILES]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapters", nargs="+", required=True, metavar="NAME=DIR")
    args = ap.parse_args()

    adapters: dict[str, Path] = {}
    for item in args.adapters:
        name, sep, d = item.partition("=")
        if not sep or not name or name in adapters:
            raise SystemExit(f"--adapters는 이름=폴더 형식이고 이름이 겹치면 안 된다: {item}")
        adapters[name] = Path(d)
    for name, d in adapters.items():
        for fname in ADAPTER_FILES:
            if not (d / fname).exists():
                raise SystemExit(f"어댑터 파일 없음: {d / fname}")
        config = json.loads((d / "adapter_config.json").read_text(encoding="utf-8"))
        if config.get("peft_type") != "LORA" or config.get("r") != 16:
            raise SystemExit(f"{name}: 예상한 어댑터(LoRA r=16)가 아님: {config.get('peft_type')}, r={config.get('r')}")
    results = [ROOT / "experiments" / "test_submission" / n for n in RESULT_CSVS]
    for r in results:
        if not r.exists():
            raise SystemExit(f"제출 CSV 없음: {r}")

    code = tracked_files()
    if not any(n.startswith("src/alteye/") for n in code) or "scripts/eval_zeroshot.py" not in code:
        raise SystemExit("코드 파일 목록이 비정상: git 저장소에서 실행했는지 확인")

    checksums = ""
    for name, d in adapters.items():
        for fname in ADAPTER_FILES:
            checksums += f"{sha256(d / fname)}  adapter_{name}/{fname}\n"
    for r in results:
        checksums += f"{sha256(r)}  results/{r.name}\n"

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(MANUAL, f"{TOP}/{MANUAL.name}")
        z.writestr(f"{TOP}/CHECKSUMS.txt", checksums)
        for name, d in adapters.items():
            for fname in ADAPTER_FILES:
                z.write(d / fname, f"{TOP}/adapter_{name}/{fname}")
        for r in results:
            z.write(r, f"{TOP}/results/{r.name}")
        for rel in code:
            z.write(ROOT / rel, f"{TOP}/{rel}")
    print(f"저장: {OUT} ({OUT.stat().st_size / 1024 / 1024:.1f} MB), 코드 {len(code)}개 + 어댑터 {len(adapters)}개 + 결과 CSV {len(results)}개")
    print(checksums, end="")


if __name__ == "__main__":
    main()
