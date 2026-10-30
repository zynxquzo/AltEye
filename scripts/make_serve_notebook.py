"""notebooks/05_serve_benchmark.ipynb 생성: Kaggle T4에서 실제 모델로 API 서버를 띄워 지연시간을 잰다(커밋 실행용).

환경·데이터·clone 셀과 어댑터 탐색 셀은 04_test_inference.ipynb의 것을 그대로 가져온다.
측정 클라이언트는 scripts/serve_benchmark.py(로컬에서 더미 서버로 검증함)이고, 이 노트북은 서버 기동과 모델 로드 시간 측정만 한다.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "notebooks" / "04_test_inference.ipynb"
DST = ROOT / "notebooks" / "05_serve_benchmark.ipynb"

nb = json.loads(SRC.read_text(encoding="utf-8"))
base = nb["cells"]  # 0 설명, 1 제목, 2 pip, 3 환경/clone, 4 어댑터 제목, 5 어댑터 탐색, ...


def lines(text):
    return text.splitlines(keepends=True)


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": lines(text)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": lines(text)}


BS = chr(92)
PIP = "!pip install -q fastapi uvicorn python-multipart requests\n"
START = '''# 서버를 백그라운드로 띄우고 /health가 응답할 때까지의 시간을 잰다. 모델 로드(베이스 모델 다운로드 포함)가 이 시간에 들어간다.
import subprocess
import sys
import time

import requests

PORT = 8000
BASE_URL = f"http://127.0.0.1:{PORT}"
cmd = [
    sys.executable, "-u", f"{REPO_DIR}/scripts/serve.py",
    "--backend", "hf", "--adapter-path", ADAPTER_DIR,
    "--rules", "numbered_prefix", "--port", str(PORT),
]
server_log = open(f"{WORK_DIR}/serve_log.txt", "w")
t_start = time.perf_counter()
server = subprocess.Popen(cmd, stdout=server_log, stderr=subprocess.STDOUT)
LOAD_SEC = None
while time.perf_counter() - t_start < 1800:
    if server.poll() is not None:
        raise RuntimeError("서버가 종료됨. serve_log.txt 확인:\\n" + open(f"{WORK_DIR}/serve_log.txt").read()[-3000:])
    try:
        if requests.get(f"{BASE_URL}/health", timeout=2).status_code == 200:
            LOAD_SEC = time.perf_counter() - t_start
            break
    except requests.RequestException:
        time.sleep(3)
assert LOAD_SEC is not None, "30분 안에 서버가 준비되지 않음"
print(f"서버 준비 완료: 모델 로드 포함 {LOAD_SEC:.1f}초")
print(requests.get(f"{BASE_URL}/health").json())
'''
BENCH = (
    "# 순차 30건 + 동시 4건 + 오류 입력. 첫 요청은 워밍업이라 통계에서 따로 표시된다.\n"
    "!python {REPO_DIR}/scripts/serve_benchmark.py --base-url {BASE_URL}" + BS + "\n"
    "  --records {TEST_RECORDS} --images-dir {TEST_IMAGES} --n 30 --concurrency 4" + BS + "\n"
    "  --out {WORK_DIR}/serve_benchmark.json\n"
)
FINISH = '''# 모델 로드 시간을 결과에 합치고 서버를 내린다.
import json

path = f"{WORK_DIR}/serve_benchmark.json"
res = json.load(open(path, encoding="utf-8"))
res["model_load_sec"] = round(LOAD_SEC, 1)
json.dump(res, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
server.terminate()
try:
    server.wait(timeout=30)
except subprocess.TimeoutExpired:
    server.kill()
print(json.dumps({k: res[k] for k in ("model_load_sec", "first_request_sec", "sequential_client_sec_excluding_first", "sequential_server_reported_sec", "concurrent", "error_inputs")}, ensure_ascii=False, indent=1))
'''

out = [
    md(
        "# API 서버 실측 — 실제 모델로 지연시간 재기 (커밋 실행용)\n\n"
        "학습한 어댑터를 `scripts/serve.py --backend hf`로 서빙하고 `scripts/serve_benchmark.py`로 순차, 동시 요청, 오류 입력을 잰다. "
        "docs/09_deployment.md 4절의 미측정 항목(서버 경유 지연, 모델 로드 시간, 동시 요청)을 채운다.\n\n"
        "- **Settings**: Internet On, GPU T4, Secrets `GITHUB_TOKEN`, Input `alteye-data`, 그리고 exp_03 학습 노트북 Output(04와 같음).\n"
        "- 실행 후 Output에서 `serve_benchmark.json`, `serve_log.txt`를 받는다. 약 15~25분(베이스 모델 다운로드 포함)."
    ),
    *base[1:4],
    md("## 어댑터 확인"),
    base[5],
    md("## 서버 설치와 기동"),
    code(PIP),
    code(START),
    md("## 지연시간 측정"),
    code(BENCH),
    md("## 정리"),
    code(FINISH),
]
nb["cells"] = out
DST.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print("cells:", len(out), "->", DST)
