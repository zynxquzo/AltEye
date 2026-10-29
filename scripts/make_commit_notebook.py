"""notebooks/02_qlora_finetune.ipynb에서 커밋 실행(Save & Run All)용 notebooks/02b_qlora_commit_run.ipynb를 만든다.

대화형 세션은 끊기면 /kaggle/working이 사라져 학습을 잃는다(2026-10-28 실제 발생). 커밋 실행은 브라우저와 무관하게 서버에서 끝까지 돌고
결과물이 버전 Output에 저장된다. 그래서 학습 470스텝을 한 번에 돌리고, 끝난 것을 확인한 뒤에만 val 520건을 한 번 평가한다.
원본 노트북의 셀을 그대로 가져오고(환경·전처리·평가), 학습과 안전 장치 셀만 새로 쓴다.
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "notebooks" / "02_qlora_finetune.ipynb"
ap = argparse.ArgumentParser()
ap.add_argument("--exp", choices=["exp02", "exp03"], default="exp02")
ARGS = ap.parse_args()
DST = ROOT / "notebooks" / ("02b_qlora_commit_run.ipynb" if ARGS.exp == "exp02" else "03_class_weight_commit_run.ipynb")

nb = json.loads(SRC.read_text(encoding="utf-8"))
cells = nb["cells"]


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.splitlines(keepends=True)}


BS = chr(92)
CONFIG_ARG = "" if ARGS.exp == "exp02" else "  --config {REPO_DIR}/configs/qlora_exp03.yaml" + BS + chr(10)
TRAIN = (
    "# 전체 학습(epoch 2 = 470스텝, 약 4시간). 청크로 나누지 않는다: 커밋 실행은 세션이 끊기지 않는다.\n"
    "# 25스텝마다 체크포인트를 저장하므로 실행이 중간에 실패해도 직전 체크포인트가 Output에 남는다.\n"
    "!python -u {REPO_DIR}/scripts/train_qlora.py" + BS + "\n"
    "  --processed-records {PROCESSED_TRAIN_DIR}/records_processed.jsonl" + BS + "\n"
    "  --raw-records {TRAIN_RECORDS}" + BS + "\n"
    "  --images-dir {PROCESSED_TRAIN_DIR}/images" + BS + "\n"
    "  --raw-images-dir {TRAIN_IMAGES}" + BS + "\n"
    + CONFIG_ARG
    + "  --out-dir {CHECKPOINT_DIR} 2>&1 | tee {WORK_DIR}/train_log.txt\n"
)
GUARD = (
    "# 학습이 끝까지 갔는지 확인한다. 중간 체크포인트로 val을 평가하면 '한 번만 평가' 원칙이 깨지므로 여기서 멈춘다.\n"
    "import glob\n"
    "_ck = sorted(glob.glob(f\"{CHECKPOINT_DIR}/checkpoint-*\"), key=lambda p: int(p.rsplit(\"-\", 1)[-1]))\n"
    "assert _ck and _ck[-1].endswith(\"checkpoint-470\"), f\"학습이 끝나지 않았다: {_ck}\"\n"
    "print(\"학습 완료:\", _ck[-1])\n"
)

out = []
out.append(md(
    ("# exp_02 QLoRA" if ARGS.exp == "exp02" else "# exp_03 QLoRA + 클래스 가중 손실") + " — 커밋 실행(Save & Run All)용\n\n"
    "대화형 세션이 끊겨 학습을 잃은 뒤(2026-10-28) 만든 노트북이다. **Save Version → Save & Run All(Commit)**으로 실행하면 브라우저를 닫아도 끝까지 돈다. "
    "순서: 환경·전처리 → 전체 학습(470스텝, 약 4시간) → 학습 완료 확인 → val 520건 평가(4파트). 결과물은 버전의 Output에 저장된다.\n\n"
    "- 설정은 `02_qlora_finetune.ipynb`와 같다(epoch 2, ft_compact, 512px, val은 학습에 쓰지 않음). 벤치마크는 이미 했으므로 건너뛴다.\n"
    "- **Settings**: Internet On, Accelerator GPU T4, Secrets `GITHUB_TOKEN`, Input `alteye-data`. 모두 02 노트북과 같다.\n"
    "- 평가는 학습이 470스텝까지 끝난 뒤에만 실행된다(셀이 확인하고 아니면 멈춘다)."
))
out += cells[1:10]            # 환경, 데이터 점검, 전처리, val 목록
out.append(md("## 3. 학습 (전체 470스텝을 한 번에)"))
out.append(code(TRAIN))
out.append(code(GUARD))
out += cells[17:23]           # 평가 설명, 파트 분할, 파트 1~4
out.append(md(
    "## 5. 결과\n\n"
    "커밋 실행이 끝나면 버전 페이지의 **Output**에서 받는다: `predictions_exp02_part1~4.jsonl`, `train_log.txt`(학습 로그), "
    "`checkpoints/checkpoint-470`(어댑터 + 옵티마이저), `checkpoints/train_manifest.json`. 예측 jsonl은 git에 커밋하지 않는다."
))

TAG = ARGS.exp
for c in out:
    src = c["source"]
    lines = src.splitlines(keepends=True) if isinstance(src, str) else src  # 원본 노트북은 셀 내용을 문자열로 두기도 한다
    c["source"] = [ln.replace("exp02", TAG) for ln in lines]
nb["cells"] = out
DST.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print("cells:", len(out), "->", DST)
