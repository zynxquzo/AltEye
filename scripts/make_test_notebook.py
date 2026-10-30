"""notebooks/04_test_inference.ipynb 생성: 학습한 어댑터로 test 600건을 추론해 리더보드 제출용 CSV를 만든다(Kaggle 커밋 실행용).

환경·데이터·clone 셀은 03_class_weight_commit_run.ipynb의 것을 그대로 가져오고, 어댑터 탐색·test 전처리·추론·제출 CSV 셀만 새로 쓴다.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "notebooks" / "03_class_weight_commit_run.ipynb"
DST = ROOT / "notebooks" / "04_test_inference.ipynb"

nb = json.loads(SRC.read_text(encoding="utf-8"))
base = nb["cells"]


def lines(text):
    return text.splitlines(keepends=True)


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": lines(text)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": lines(text)}


BS = chr(92)
ADAPTER = '''# 어댑터 폴더를 /kaggle/input 아래에서 찾는다. 학습 노트북의 Output을 Input으로 추가하면 .../checkpoints/checkpoint-470 으로 들어온다.
# checkpoint-470 후보가 정확히 하나가 아니면 멈춘다(exp_02와 exp_03 어댑터가 같이 들어 있으면 어느 것으로 제출하는지 모호해지므로).
# 직접 정하려면 ADAPTER_DIR에 경로를 적는다.
import glob
import os

ADAPTER_DIR = ""   # 예: "/kaggle/input/notebooks/<user>/<notebook>/checkpoints/checkpoint-470"

if not ADAPTER_DIR:
    found = sorted(glob.glob("/kaggle/input/**/adapter_config.json", recursive=True))
    found = [os.path.dirname(p) for p in found if os.path.exists(os.path.join(os.path.dirname(p), "adapter_model.safetensors"))]
    print("어댑터 후보:", *found, sep="\\n  ")
    # 학습은 마지막 체크포인트 둘(예: 450, 470)을 남긴다. 제출에는 학습이 끝난 checkpoint-470만 쓴다.
    found = [p for p in found if os.path.basename(p) == "checkpoint-470"]
    assert len(found) == 1, "checkpoint-470 어댑터가 정확히 하나여야 합니다. 위 후보를 보고 ADAPTER_DIR을 직접 지정하세요."
    ADAPTER_DIR = found[0]
for name in ["adapter_config.json", "adapter_model.safetensors"]:
    assert os.path.exists(os.path.join(ADAPTER_DIR, name)), f"{name} 없음: {ADAPTER_DIR}"
print("사용할 어댑터:", ADAPTER_DIR)
'''
PRE = (
    "PROCESSED_TEST_DIR = f\"{WORK_DIR}/processed/test\"\n"
    "!python {REPO_DIR}/scripts/preprocess_data.py --split test " + BS + "\n"
    "  --raw-dir {TEST_DIR} --out-dir {PROCESSED_TEST_DIR}\n"
    "\n"
    "# 600건이 모두 처리됐는지(실패한 이미지가 있으면 추론이 원본 이미지로 대체하므로 알려만 준다)\n"
    "import glob\n"
    "n_img = len(glob.glob(f\"{PROCESSED_TEST_DIR}/images/*\"))\n"
    "print(f\"전처리된 이미지 {n_img}장 / test 600건\")\n"
)
INFER = (
    "# test 600건 추론(약 30분). 중간에 끊겨도 같은 --output으로 다시 실행하면 처리한 레코드는 건너뛴다.\n"
    "!python -u {REPO_DIR}/scripts/eval_zeroshot.py --backend hf --model Qwen/Qwen2.5-VL-7B-Instruct" + BS + "\n"
    "  --device cuda:0 --load-in-4bit --prompt-version ft_compact --max-image-side 512 --max-new-tokens 24" + BS + "\n"
    "  --adapter-path {ADAPTER_DIR}" + BS + "\n"
    "  --metadata {TEST_RECORDS}" + BS + "\n"
    "  --processed-images-dir {PROCESSED_TEST_DIR}/images" + BS + "\n"
    "  --raw-images-dir {TEST_IMAGES}" + BS + "\n"
    "  --output {WORK_DIR}/predictions_test.jsonl 2>&1 | tee {WORK_DIR}/infer_log.txt\n"
)
SUBMIT = (
    "# 제출 CSV 생성과 형식 검증. 예측이 빠진 레코드가 있으면 여기서 멈춘다(실패 목록은 predictions_test.jsonl.failures.jsonl).\n"
    "# 빠진 레코드는 위 추론 셀을 다시 실행하면 그 레코드만 다시 처리된다.\n"
    "!python {REPO_DIR}/scripts/make_submission.py --predictions {WORK_DIR}/predictions_test.jsonl" + BS + "\n"
    "  --sample-submission {SAMPLE_SUBMISSION} --out {WORK_DIR}/submission.csv\n"
    "!head -3 {WORK_DIR}/submission.csv\n"
)

out = [
    md(
        "# test 600건 추론과 제출 CSV 만들기 — 커밋 실행(Save & Run All)용\n\n"
        "학습은 하지 않는다. 이미 학습한 LoRA 어댑터를 불러와 test 600건을 추론하고 `submission.csv`(`record_id,label`)를 만든다.\n\n"
        "- **Settings**: Internet On, Accelerator GPU T4, Secrets `GITHUB_TOKEN`, Input `alteye-data`.\n"
        "- **추가 Input**: 제출에 쓸 학습 노트북(exp_03)의 Output. Add Input → Notebook Output에서 해당 노트북을 고른다.\n"
        "- 실행 후 Output에서 `submission.csv`, `predictions_test.jsonl`, `infer_log.txt`를 받는다."
    ),
    *base[1:4],
    md("## 어댑터 확인"),
    code(ADAPTER),
    md("## test 전처리 (이미지 형식 정규화)"),
    code(PRE),
    md("## 추론 (약 30분)"),
    code(INFER),
    md("## 제출 CSV"),
    code(SUBMIT),
    md("## 결과\n\nOutput의 `submission.csv`를 리더보드에 제출한다. 제출 전에 로컬에서 `scripts/make_submission.py`로 한 번 더 검증해도 된다."),
]
nb["cells"] = out
DST.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print("cells:", len(out), "->", DST)
