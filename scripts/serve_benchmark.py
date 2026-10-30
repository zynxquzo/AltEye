"""실행 중인 AltEye API 서버의 지연시간을 잰다(순차, 동시 요청, 오류 입력). GPU 서버는 Kaggle 노트북 05번이 띄운다.

    python scripts/serve_benchmark.py --base-url http://127.0.0.1:8000 \
        --records <records.csv> --images-dir <images> --n 30 --concurrency 4 --out serve_benchmark.json

측정하는 것:
- 순차 N건의 클라이언트 왕복 시간과 서버가 보고한 latency_ms (p50, p95, 평균, 최대)
- 동시 요청 K개를 한꺼번에 보냈을 때의 전체 소요 시간과 건별 시간 (모델 락 때문에 직렬화되는지)
- 오류 입력(빈 파일, 이미지가 아닌 파일)의 응답 코드와 오류 코드
첫 요청(워밍업)은 순차 통계에서 따로 표시한다.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests


def percentile(values, q):
    s = sorted(values)
    return s[min(len(s) - 1, int(len(s) * q))]


def summarize(values):
    return {
        "n": len(values),
        "mean": round(statistics.mean(values), 3),
        "p50": round(statistics.median(values), 3),
        "p95": round(percentile(values, 0.95), 3),
        "max": round(max(values), 3),
        "min": round(min(values), 3),
    }


def post_record(base_url, row, images_dir, timeout):
    path = Path(images_dir) / row["image_file"]
    data = {
        "alt_text": row.get("alt_text", ""),
        "page_title": row.get("page_title", ""),
        "context_text": row.get("context_text", ""),
        "in_link": row.get("in_link", "false").lower(),
        "link_dest": row.get("link_dest", ""),
        "heading_path": row.get("heading_path", ""),
    }
    t0 = time.perf_counter()
    with open(path, "rb") as f:
        r = requests.post(f"{base_url}/v1/judge", files={"image": (path.name, f)}, data=data, timeout=timeout)
    return time.perf_counter() - t0, r


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--records", required=True, type=Path)
    ap.add_argument("--images-dir", required=True, type=Path)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--timeout", type=float, default=180)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    with open(args.records, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    # 앞쪽 레코드가 한 사이트에 몰려 있을 수 있어 일정한 간격으로 뽑는다
    step = max(1, len(rows) // (args.n + args.concurrency))
    picked = rows[::step][: args.n + args.concurrency]
    seq_rows, conc_rows = picked[: args.n], picked[args.n : args.n + args.concurrency]

    health = requests.get(f"{args.base_url}/health", timeout=30).json()
    print("서버:", health)

    seq, server_ms, labels = [], [], {}
    failures = []
    for row in seq_rows:
        try:
            elapsed, r = post_record(args.base_url, row, args.images_dir, args.timeout)
        except Exception as e:  # noqa: BLE001
            failures.append(f"{row['record_id']}: {type(e).__name__}: {e}")
            continue
        if r.status_code != 200:
            failures.append(f"{row['record_id']}: HTTP {r.status_code} {r.text[:120]}")
            continue
        body = r.json()
        seq.append(elapsed)
        server_ms.append(body["latency_ms"] / 1000)
        labels[body["label"]] = labels.get(body["label"], 0) + 1
    result = {"server": health, "failures": failures, "labels": labels}
    if seq:
        result["sequential_client_sec"] = summarize(seq)
        result["sequential_client_sec_excluding_first"] = summarize(seq[1:]) if len(seq) > 1 else None
        result["sequential_server_reported_sec"] = summarize(server_ms)
        result["first_request_sec"] = round(seq[0], 3)

    # 동시 요청
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=len(conc_rows)) as ex:
        futs = [ex.submit(post_record, args.base_url, row, args.images_dir, args.timeout) for row in conc_rows]
        outs = []
        for fu in futs:
            try:
                elapsed, r = fu.result()
                outs.append((elapsed, r.status_code))
            except Exception as e:  # noqa: BLE001
                outs.append((None, f"{type(e).__name__}"))
    total = time.perf_counter() - t0
    result["concurrent"] = {
        "requests": len(conc_rows),
        "total_wall_sec": round(total, 3),
        "per_request_sec": [round(e, 3) if e is not None else None for e, _ in outs],
        "status": [s for _, s in outs],
    }

    # 오류 입력
    errs = {}
    for name, payload in {"empty_image": b"", "not_an_image": b"hello, this is not an image"}.items():
        r = requests.post(f"{args.base_url}/v1/judge", files={"image": (f"{name}.png", payload)}, data={"alt_text": "x"}, timeout=60)
        errs[name] = {"status": r.status_code, "error": r.json().get("error") if r.headers.get("content-type", "").startswith("application/json") else None}
    result["error_inputs"] = errs

    text = json.dumps(result, ensure_ascii=False, indent=2)
    print(text)
    if args.out:
        args.out.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
