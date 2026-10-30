"""notebooks/06_full_data_commit_run.ipynb 생성: exp_04(train+val 전체로 재학습) -> test 추론 -> imp_08 후처리 -> 제출 CSV -> 점검(커밋 실행용).

환경·데이터·전처리 셀은 03_class_weight_commit_run.ipynb의 것을 그대로 가져온다. 학습은 configs/qlora_exp04.yaml(data.train_splits: [train, val]).
사전 등록한 sanity gate(experiments/exp_04_full_data/config.yaml)는 마지막 셀이 계산해 출력한다. 강제로 멈추지는 않고 판단은 사람이 한다.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "notebooks" / "03_class_weight_commit_run.ipynb"
DST = ROOT / "notebooks" / "06_full_data_commit_run.ipynb"

nb = json.loads(SRC.read_text(encoding="utf-8"))
base = nb["cells"]  # 0 설명, 1 환경 제목, 2 pip, 3 환경/clone, 4~5 데이터 점검, 6~7 전처리, 8~9 val 목록, ...


def lines(text):
    return text.splitlines(keepends=True)


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": lines(text)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": lines(text)}


BS = chr(92)
TRAIN = (
    "# exp_04: train + val 2,400건 전체로 학습(2 epoch = 600스텝, 약 4.6시간). 25스텝마다 체크포인트를 저장한다.\n"
    "!python -u {REPO_DIR}/scripts/train_qlora.py" + BS + "\n"
    "  --processed-records {PROCESSED_TRAIN_DIR}/records_processed.jsonl" + BS + "\n"
    "  --raw-records {TRAIN_RECORDS}" + BS + "\n"
    "  --images-dir {PROCESSED_TRAIN_DIR}/images" + BS + "\n"
    "  --raw-images-dir {TRAIN_IMAGES}" + BS + "\n"
    "  --config {REPO_DIR}/configs/qlora_exp04.yaml" + BS + "\n"
    "  --out-dir {CHECKPOINT_DIR} 2>&1 | tee {WORK_DIR}/train_log.txt\n"
)
GUARD = '''# 학습이 600스텝까지 끝났는지 확인한다. 아니면 여기서 멈춘다(중간 체크포인트로 test를 추론하면 sanity gate가 의미 없다).
import glob

_ck = sorted(glob.glob(f"{CHECKPOINT_DIR}/checkpoint-*"), key=lambda p: int(p.rsplit("-", 1)[-1]))
assert _ck and _ck[-1].endswith("checkpoint-600"), f"학습이 끝나지 않았다: {_ck}"
FINAL_CKPT = _ck[-1]
print("학습 완료:", FINAL_CKPT)
'''
PRE = (
    "PROCESSED_TEST_DIR = f\"{WORK_DIR}/processed/test\"\n"
    "!python {REPO_DIR}/scripts/preprocess_data.py --split test" + BS + "\n"
    "  --raw-dir {TEST_DIR} --out-dir {PROCESSED_TEST_DIR}\n"
)
INFER = (
    "# test 600건 추론(약 30분). 끊겨도 같은 --output으로 다시 실행하면 처리한 레코드는 건너뛴다.\n"
    "!python -u {REPO_DIR}/scripts/eval_zeroshot.py --backend hf --model Qwen/Qwen2.5-VL-7B-Instruct" + BS + "\n"
    "  --device cuda:0 --load-in-4bit --prompt-version ft_compact --max-image-side 512 --max-new-tokens 24" + BS + "\n"
    "  --adapter-path {FINAL_CKPT}" + BS + "\n"
    "  --metadata {TEST_RECORDS}" + BS + "\n"
    "  --processed-images-dir {PROCESSED_TEST_DIR}/images" + BS + "\n"
    "  --raw-images-dir {TEST_IMAGES}" + BS + "\n"
    "  --output {WORK_DIR}/predictions_test.jsonl 2>&1 | tee {WORK_DIR}/infer_log.txt\n"
)
SUBMIT = (
    "# imp_08 후처리를 적용하고 제출 CSV를 만든다. 후처리 전 CSV(submission_exp04.csv)도 참고용으로 같이 만든다. 제출은 imp08 버전.\n"
    "!python {REPO_DIR}/scripts/apply_rules_to_predictions.py --predictions {WORK_DIR}/predictions_test.jsonl" + BS + "\n"
    "  --records {TEST_RECORDS} --rules numbered_prefix --out {WORK_DIR}/predictions_test_imp08.jsonl\n"
    "!python {REPO_DIR}/scripts/make_submission.py --predictions {WORK_DIR}/predictions_test.jsonl" + BS + "\n"
    "  --sample-submission {SAMPLE_SUBMISSION} --out {WORK_DIR}/submission_exp04.csv\n"
    "!python {REPO_DIR}/scripts/make_submission.py --predictions {WORK_DIR}/predictions_test_imp08.jsonl" + BS + "\n"
    "  --sample-submission {SAMPLE_SUBMISSION} --out {WORK_DIR}/submission_exp04_imp08.csv\n"
)
GATES = '''# 사전 등록한 sanity gate(experiments/exp_04_full_data/config.yaml). 통과 여부만 출력한다. 판단과 제출은 사람이 한다.
import collections
import csv
import json
import re

report = []
log = open(f"{WORK_DIR}/train_log.txt", encoding="utf-8", errors="replace").read()
steps = [(int(a), int(b), float(c)) for a, b, c in re.findall(r"\\[step (\\d+)/(\\d+)\\][^\\n]*? loss ([0-9.]+)", log)]
last = [loss for s, total, loss in steps if s > 575]
g1 = bool(last) and sum(last) / len(last) <= 0.2
report.append(f"(1) 마지막 25스텝 평균 loss {sum(last) / max(len(last), 1):.4f} (기준 0.2 이하, 기록된 스텝 {len(steps)}개): {'통과' if g1 else '확인 필요'}")

rows = list(csv.DictReader(open(f"{WORK_DIR}/submission_exp04_imp08.csv", encoding="utf-8")))
dist = collections.Counter(r["label"] for r in rows)
share = lambda k: dist.get(k, 0) / len(rows)
g2 = 0.55 <= share("적절") <= 0.80 and 0.10 <= share("불충분형") <= 0.35 and len([k for k, v in dist.items() if v > 0]) >= 5
report.append(f"(2) 예측 분포 {dict(dist)} (적절 {share('적절'):.1%}, 불충분형 {share('불충분형'):.1%}; 기준 적절 55~80%, 불충분형 10~35%, 5개 라벨 이상): {'통과' if g2 else '확인 필요'}")

prev = {r["record_id"]: r["label"] for r in csv.DictReader(open(f"{REPO_DIR}/experiments/test_submission/submission_exp03_imp08.csv", encoding="utf-8"))}
agree = sum(1 for r in rows if prev[r["record_id"]] == r["label"]) / len(rows)
g3 = agree >= 0.80
report.append(f"(3) 현재 최고 제출(exp_03 + imp_08)과 일치율 {agree:.1%} (기준 80% 이상): {'통과' if g3 else '확인 필요'}")

import os
fails = f"{WORK_DIR}/predictions_test.jsonl.failures.jsonl"
n_fail = sum(1 for _ in open(fails)) if os.path.exists(fails) else 0
g4 = n_fail == 0 and len(rows) == 600
report.append(f"(4) 예측 실패 {n_fail}건, 제출 CSV {len(rows)}행: {'통과' if g4 else '확인 필요'}")

flows = collections.Counter((prev[r["record_id"]], r["label"]) for r in rows if prev[r["record_id"]] != r["label"])
report.append("exp_03+imp_08 대비 바뀐 예측 흐름 상위: " + str(flows.most_common(8)))
verdict = "모든 sanity gate 통과: 제출해도 된다" if all([g1, g2, g3, g4]) else "확인 필요한 gate가 있다: 제출 전에 알려줄 것"
report.append(verdict)
text = "\\n".join(report)
print(text)
open(f"{WORK_DIR}/sanity_report.txt", "w", encoding="utf-8").write(text + "\\n")
'''

out = [
    md(
        "# exp_04 — train+val 2,400건으로 재학습, test 추론, 제출 CSV (커밋 실행, Save & Run All)\n\n"
        "exp_03과 같은 설정(`configs/qlora_exp03.yaml`)에서 학습 데이터에 고정 val 520건을 합친 것만 다르다(`configs/qlora_exp04.yaml`). "
        "val이 학습에 들어가므로 val 평가는 하지 않는다. 순서: 환경·전처리 -> 학습(600스텝, 약 4.6시간) -> 완료 확인 -> test 600건 추론 -> imp_08 후처리 -> 제출 CSV -> sanity gate 점검.\n\n"
        "- 사전 등록한 기준: `experiments/exp_04_full_data/config.yaml`(채택 기준: 리더보드 종합 > 0.6134).\n"
        "- **Settings**: Internet On, GPU T4, Secrets `GITHUB_TOKEN`, Input `alteye-data`. **다른 학습 노트북 Output은 추가하지 않는다**(이 노트북이 직접 학습한다).\n"
        "- 총 약 5.5시간. Kaggle 주당 GPU 할당량(30시간)의 남은 시간을 먼저 확인할 것.\n"
        "- 결과물(Output): `submission_exp04_imp08.csv`(제출용), `submission_exp04.csv`(후처리 전, 참고), `predictions_test.jsonl`, `train_log.txt`, "
        "`infer_log.txt`, `sanity_report.txt`, `checkpoints/checkpoint-600`."
    ),
    *base[1:10],
    md("## 3. 학습 (train + val 2,400건, 600스텝)"),
    code(TRAIN),
    code(GUARD),
    md("## 4. test 600건 추론"),
    code(PRE),
    code(INFER),
    md("## 5. imp_08 후처리와 제출 CSV"),
    code(SUBMIT),
    md("## 6. sanity gate 점검 (사전 등록 기준)"),
    code(GATES),
    md("## 결과\n\n`sanity_report.txt`가 모든 gate 통과이면 `submission_exp04_imp08.csv`를 리더보드에 낸다. 채택 기준은 종합 점수 0.6134 초과다. `checkpoint-600`은 보관용(채택 시 모델 자료에 넣을 어댑터)."),
]
nb["cells"] = out
DST.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print("cells:", len(out), "->", DST)
