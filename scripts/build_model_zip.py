"""제출용 모델자료 zip을 만든다: 어댑터 + 실행에 필요한 코드·설정 + 실행 매뉴얼.

    python scripts/build_model_zip.py --adapter-dir checkpoints/exp04_checkpoint-600

코드와 설정은 git에 추적되는 파일 중 src/, scripts/, configs/, requirements.txt, pyproject.toml만 넣는다(데이터·결과·문서·테스트는 제외).
어댑터는 adapter_config.json, adapter_model.safetensors 두 파일만 넣고 sha256을 CHECKSUMS.txt에 적는다.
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
    ap.add_argument("--adapter-dir", required=True, type=Path)
    args = ap.parse_args()

    for name in ADAPTER_FILES:
        if not (args.adapter_dir / name).exists():
            raise SystemExit(f"어댑터 파일 없음: {args.adapter_dir / name}")
    config = json.loads((args.adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    if config.get("peft_type") != "LORA" or config.get("r") != 16:
        raise SystemExit(f"예상한 어댑터(LoRA r=16)가 아님: {config.get('peft_type')}, r={config.get('r')}")

    code = tracked_files()
    if not any(n.startswith("src/alteye/") for n in code) or "scripts/eval_zeroshot.py" not in code:
        raise SystemExit("코드 파일 목록이 비정상: git 저장소에서 실행했는지 확인")

    sums = {name: sha256(args.adapter_dir / name) for name in ADAPTER_FILES}
    checksums = "".join(f"{digest}  adapter/{name}\n" for name, digest in sums.items())

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(MANUAL, f"{TOP}/{MANUAL.name}")
        z.writestr(f"{TOP}/CHECKSUMS.txt", checksums)
        for name in ADAPTER_FILES:
            z.write(args.adapter_dir / name, f"{TOP}/adapter/{name}")
        for rel in code:
            z.write(ROOT / rel, f"{TOP}/{rel}")
    print(f"저장: {OUT} ({OUT.stat().st_size / 1024 / 1024:.1f} MB), 코드 {len(code)}개 + 어댑터 {len(ADAPTER_FILES)}개")
    print(checksums, end="")


if __name__ == "__main__":
    main()
