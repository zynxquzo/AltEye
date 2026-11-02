"""notebooks/07_seed_member_commit_run.ipynb 생성: exp_05(exp_04와 seed만 다른 재학습) -> test 추론 -> imp_08 -> 제출 CSV -> 점검.

06_full_data_commit_run.ipynb(make_exp04_notebook.py)의 셀을 그대로 쓰고 이름만 바꾼다.
- 설정: configs/qlora_exp05.yaml(seed 7). 산출 CSV: submission_exp05_imp08.csv
- sanity gate (3)의 비교 대상을 exp_03 + imp_08에서 exp_04 + imp_08 제출로 바꾼다.
이 구성원은 단독 제출하지 않고 scripts/ensemble_vote.py로 exp_04, exp_03과 다수결을 낸다(experiments/exp_05_seed_ensemble/config.yaml).
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "notebooks" / "06_full_data_commit_run.ipynb"
DST = ROOT / "notebooks" / "07_seed_member_commit_run.ipynb"

HEAD = """# exp_05 — exp_04와 seed만 다른 재학습, test 추론 (앙상블 구성원, 커밋 실행, Save & Run All)

설정은 exp_04와 같고 `training.seed`만 42에서 7로 다르다(학습 샘플 순서가 바뀐다)(`configs/qlora_exp05.yaml`). 학습 데이터는 train + val 2,400건이라 val 평가는 하지 않는다. 순서: 환경·전처리 -> 학습(600스텝, 약 4.6시간) -> 완료 확인 -> test 600건 추론 -> imp_08 후처리 -> 제출 CSV -> sanity gate 점검.

- **이 모델은 단독으로 제출하지 않는다.** 결과 CSV를 exp_04, exp_03 결과와 다수결로 합쳐 제출한다(`scripts/ensemble_vote.py`, 사전 등록: `experiments/exp_05_seed_ensemble/config.yaml`).
- **Settings**: Internet On, GPU T4, Secrets `GITHUB_TOKEN`, Input `alteye-data`. **다른 학습 노트북 Output은 추가하지 않는다**(이 노트북이 직접 학습한다).
- 총 약 5.5시간. Kaggle 주당 GPU 할당량(30시간)의 남은 시간을 먼저 확인할 것.
- 결과물(Output): `submission_exp05_imp08.csv`(앙상블 입력), `submission_exp05.csv`(참고), `predictions_test.jsonl`, `train_log.txt`, `infer_log.txt`, `sanity_report.txt`.
- sanity gate (3)은 exp_04 + imp_08 제출과 일치율 80% 이상을 요구한다(같은 설정에 seed만 다르다).
"""
TAIL = """## 결과

`sanity_report.txt`가 모든 gate 통과이면 `submission_exp05_imp08.csv`를 내려받아 앙상블 입력으로 쓴다. 이 CSV 자체는 리더보드에 내지 않는다. 앙상블 채택 기준은 종합 점수 0.6243 초과다.
"""

nb = json.loads(SRC.read_text(encoding="utf-8"))
PREV = "@@PREV_CSV@@"
PREV_TXT = "@@PREV_TXT@@"
for cell in nb["cells"]:
    text = "".join(cell["source"])
    text = text.replace("submission_exp03_imp08", PREV)
    text = text.replace("exp_03 + imp_08", PREV_TXT).replace("exp_03+imp_08", PREV_TXT)
    text = text.replace("exp_04", "exp_05").replace("exp04", "exp05")
    text = text.replace(PREV, "submission_exp04_imp08").replace(PREV_TXT, "exp_04 + imp_08")
    text = text.replace("0.6134", "0.6243")
    cell["source"] = text.splitlines(keepends=True)

nb["cells"][0]["source"] = HEAD.splitlines(keepends=True)
nb["cells"][-1]["source"] = TAIL.splitlines(keepends=True)
DST.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print("cells:", len(nb["cells"]), "->", DST)
