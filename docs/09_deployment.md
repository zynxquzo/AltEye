# 09. 최종 서비스화

**최종 수정일**: 2026-10-30
**상태**: 진행중 (API·데모·실패 처리 구현 및 테스트 완료, test 추론 노트북·제출 CSV 도구 준비 완료. Kaggle 실행, 리더보드 제출, GPU 서빙 실측과 스크린샷은 미완)

## 1. 무엇을 서비스하는가

웹 페이지의 이미지 한 장과 그 alt 텍스트, 주변 문맥을 받아 alt가 적절한지 7범주(적절, 무의미형, 파일명형, 중복형, 장식오용형, 불충분형, 무관형) 중 하나로 판정한다. 응답에는 적절/부적절 이진 값도 같이 담아, 접근성 검사 도구가 "통과/수정 필요"만 볼 수도 있게 했다.

서비스 대상 모델은 **Qwen2.5-VL-7B-Instruct 4bit + LoRA 어댑터(파인튜닝)**이다. 제로샷 모델은 binary F1 0.48로 상수 예측기(0.497) 수준이라 서비스 대상이 아니며, `scripts/serve.py`가 어댑터 없이 hf 백엔드를 시작하지 않는다.

### 어떤 어댑터를 쓰는가

| 어댑터 | val binary F1 | macro F1 | 비고 |
|---|---|---|---|
| exp_02 | 0.752 | 0.556 | 로컬 `checkpoints/checkpoint-470`에 백업 있음 |
| **exp_03 (채택)** | **0.765** | **0.618** | 중복형 F1 0.571이나 무의미형 F1 0.483(한 페이지 거짓 양성 12건). Kaggle 버전 Output에만 있음 |

exp_03이 사전 기준을 충족해 기본 모델로 채택했지만, 무의미형 거짓 양성 위험이 있다(08 문서 9절). 서비스 응답의 `model` 필드로 어떤 어댑터가 판정했는지 알 수 있다. **exp_03 어댑터를 로컬로 받기 전까지는 exp_02로 서빙할 수 있다.**

## 2. API 스펙

`scripts/serve.py`가 FastAPI 서버를 띄운다. 자동 문서는 `/docs`.

### `POST /v1/judge` (multipart/form-data)

| 필드 | 필수 | 설명 |
|---|---|---|
| `image` | 예 | png, jpg, gif, bmp, webp, svg. 10MB 이하 |
| `alt_text` | 아니오 | 판정할 alt. 빈 문자열이면 빈 alt 판정 |
| `context_text` | 아니오 | 이미지 주변 텍스트(500자까지 사용) |
| `page_title` | 아니오 | 페이지 제목 |
| `heading_path` | 아니오 | `" > "`로 이은 제목 경로 |
| `in_link` | 아니오 | 이미지가 링크 안에 있는지(기본 false) |
| `link_dest` | 아니오 | 링크의 **표시 텍스트**(링크 URL이 아님) |

성공(200):

```json
{
  "label": "불충분형",
  "binary": "부적절",
  "rationale": "(근거 없음)",
  "warnings": ["context_missing"],
  "rules_applied": [],
  "latency_ms": 2610,
  "model": "qwen2.5-vl-7b+lora(...)"
}
```

`rationale`은 파인튜닝 모델이 라벨만 출력하도록 학습돼 있어 보통 "(근거 없음)"이다. 근거 문장이 필요하면 별도 설계가 필요하다(한계 참고).

### `GET /health`
`{"status": "ok", "model": ..., "rules": [...]}`

### `GET /`
브라우저 데모 페이지(이미지 선택, alt와 문맥 입력, 결과 표시).

### 사용 예

```bash
curl -F image=@photo.png -F alt_text="대구 동구 금호강 물놀이 행사 사진" -F context_text="금호강변 여름 행사 안내" http://localhost:8000/v1/judge
```

## 3. 실행 방법

모델 없이 API 배선만 확인(판정은 무작위 더미이며 근거에 `[더미]`가 붙는다):

```bash
python scripts/serve.py --backend dummy
```

실제 모델(CUDA GPU, 4bit 7B 약 9.5GiB VRAM. 로컬은 CPU 전용이라 현재 실측 불가):

```bash
python scripts/serve.py --backend hf --adapter-path path/to/checkpoint-470
```

설치: `pip install -e .[serve]`(fastapi, uvicorn, python-multipart, httpx).

학습과 같은 입력을 쓴다: `ft_compact` 프롬프트, 긴 변 512px, 4bit nf4, `max_new_tokens 24`.

## 4. 추론 지연시간

**실측(T4 GPU, 4bit 7B + 어댑터, val 520건 순차 처리, `elapsed_sec` 합산)**: 이 수치는 평가 스크립트에서 이미지 로드부터 생성까지의 시간이고 HTTP 처리는 포함하지 않는다.

| 어댑터 | 평균 | 중앙값 | p95 | 최대 | 최소 |
|---|---|---|---|---|---|
| exp_02 | 2.48초 | 2.4초 | 3.0초 | 4.2초 | 2.0초 |
| exp_03 | 2.54초 | 2.5초 | 3.1초 | 3.8초 | 2.1초 |

**서버 오버헤드 실측(더미 판정기, 로컬 CPU, 600x400 PNG, 5회)**: 엔진 내부 8ms(이미지 표준화 + 레코드 조립). curl 포함 왕복 약 0.22~0.30초는 대부분 curl 프로세스 기동이다. 모델 지연에 비하면 무시할 수준이다.

따라서 **GPU 한 장에서 요청 한 건당 약 2.5~3초, 처리량은 초당 0.4건 내외**다. 동시 요청은 락으로 직렬화되므로 대기가 `queue_timeout_sec`(60초)를 넘으면 503 `busy`를 돌려준다. 첫 요청 전 모델 로드 시간은 측정하지 않았다(서버 기동 시 1회).

**미측정**: 실제 서버 경유 end-to-end 지연, 동시 요청 부하, 모델 로드 시간, 콜드 스타트. GPU 환경에서 서버를 띄워 확인해야 한다.

## 5. 실패 처리

원칙: **실패했을 때 라벨을 추측해서 채우지 않는다.** "판정 불가"를 "적절"로 돌려주면 접근성 검사에서 잘못 통과한다. 단, 입력이 불완전해도 판정은 가능한 경우(문맥 없음, 빈 alt)는 판정하고 `warnings`로 알린다.

| 상황 | 동작 | 응답 |
|---|---|---|
| 이미지 파일이 비어 있음 | 거절 | 422 `image_empty` |
| 이미지가 10MB 초과 | 거절 | 413 `image_too_large` |
| 이미지 형식 불명, 손상(잘림 등) | 거절 | 422 `image_unreadable` |
| 이미지 필드 없음 | 거절 | 422 (FastAPI 검증) |
| 모델 오류(OOM 등) | 라벨 없이 오류 | 503 `model_failure` |
| 대기열 포화(60초) | 라벨 없이 오류 | 503 `busy` |
| 문맥 없음(주변 텍스트, 제목, 경로 모두 비어 있음) | 판정하고 경고 | 200 + `context_missing` |
| alt가 비어 있음 | 판정하고 경고(빈 alt는 정당한 입력) | 200 + `alt_empty` |
| alt가 500자 초과 | 앞부분만 사용, 경고 | 200 + `alt_truncated` |
| SVG | PNG로 변환해 판정 | 200 + `image_rasterized` |
| PNG 보조 청크 손상 | 복구해 판정 | 200 + `image_repaired` |
| 모델 응답을 JSON으로 못 읽음 | 텍스트 스캔, 그래도 실패하면 불충분형 | 200 + `parse_fallback`(신뢰도 낮음) |

큰 이미지는 `HFVLMJudge`가 OOM 시 절반씩 줄여 재시도하고 floor 아래에서 포기해 `model_failure`가 된다. 임시 파일은 성공·실패와 무관하게 요청이 끝나면 삭제한다(테스트로 확인).

**아직 다루지 않는 실패**: `image_url`로 이미지를 받아오는 방식은 지원하지 않는다(서버가 임의 URL을 가져오면 SSRF 위험이 있어 의도적으로 제외, 클라이언트가 업로드한다). 요청 인증과 속도 제한도 없다.

## 6. 후처리 규칙

`--rules empty_alt filename_ext`로 켤 수 있고 **기본은 끈다**. 근거:
- empty_alt: 파인튜닝 모델은 val 빈 alt 정답 적절 103건을 103/103 맞혔다(exp_02). 규칙이 더할 것이 거의 없다.
- filename_ext: 파일명형은 exp_02에서 이미 F1 1.0, exp_03에서 0.974다.
- dup_link_text(imp_05)는 기각됐으므로 쓰지 않는다. `--rules`에 넣으면 동작은 하지만 권장하지 않는다.

## 7. 데모 사용법

1. `python scripts/serve.py --backend dummy`(또는 hf)
2. 브라우저에서 `http://localhost:8000/` 열기
3. 이미지 선택 → alt, 주변 텍스트 입력 → 판정하기
4. 결과 배지(적절은 통과, 그 외는 수정 필요), 근거, 경고, 처리 시간 확인

더미 백엔드로 화면 렌더링과 폼 동작은 확인했다(2026-10-29, 다크 모드 포함). **실제 모델로 찍은 스크린샷/GIF는 아직 없다**(로컬에 GPU가 없음). GPU 환경에서 서버를 띄운 뒤 추가한다.

## 8. 한계와 남은 일

- 실제 모델 서빙을 이 저장소 환경에서 실행해 보지 못했다. `HFVLMJudge`와 `serve.py`의 hf 경로는 평가 때와 같은 코드·인자(`ft_compact`, 512px, 4bit, 24토큰)를 쓰지만 서버 경유 검증은 아직이다. 로컬 CPU에서는 4bit 로드가 불가능하다.
- 성능은 val 520건 기준이다. 대회 test에는 경계 사례가 18%인데 val에는 5건뿐이고 우리 모델은 그 5건을 전부 틀렸다(07 문서). **실서비스에서 경계 사례(장식 이미지에 설명을 단 경우)는 약하다.**
- 무의미형 오탐 위험(exp_03): 숫자가 붙은 짧은 이름("원문자료N" 형태)을 무의미형으로 판정할 수 있다.
- 근거 문장이 없다. 라벨만 출력하도록 학습했다.
- 인증, 속도 제한, 다중 GPU 배포는 범위 밖이다.
- exp_03 어댑터를 Kaggle Output에서 내려받아 로컬에 백업해야 한다.

## 9. 리더보드 제출 (test 600건, 2026-10-29 준비)

제출 CSV는 `record_id,label` 헤더, 600행, 라벨 7종이다. 정답은 대회 측이 가지고 있어 우리는 test 점수를 미리 계산할 수 없다. val에서 낸 점수(exp_03 binary 0.765, macro 0.618)가 기대치이며, test에서 같다는 보장은 없다.

### 절차와 도구
| 단계 | 도구 | 비고 |
|---|---|---|
| test 추론 | `notebooks/04_test_inference.ipynb`(`scripts/make_test_notebook.py`로 생성) | Kaggle 커밋 실행. 어댑터는 학습 노트북 Output을 Input으로 추가해 자동 탐색, 후보가 하나가 아니면 중단 |
| 제출 CSV 생성·검증 | `scripts/make_submission.py` | sample_submission과 ID 집합·순서 일치, 7범주, 예측 누락 시 중단(`--fill-missing`을 줘야만 채움), BOM 없는 UTF-8 |
| 제출 전 확인 | 로컬에서 같은 스크립트로 재검증 | |

### 로컬 사전 검증 (GPU 없이 한 것)
- test 데이터(`koaltq_test_public`) 600건이 스키마 검증을 통과하고 이미지 600장이 모두 존재한다. records.csv와 sample_submission.csv의 md5가 노트북에 적은 값과 같다.
- test 전처리(`preprocess_data.py --split test`): 600건 전부 성공(ok 590, SVG 래스터화 10).
- 더미 백엔드로 `eval_zeroshot.py`(test CSV 입력) -> `make_submission.py`까지 끝까지 돌려 600행 CSV가 만들어지는 것을 확인했다. 모델 추론 자체는 Kaggle에서만 실행할 수 있어 이 부분은 미검증이다.
- 단위 테스트 6건(순서, BOM 없음, 누락 중단, 명시적 채움, 모르는 ID·잘못된 라벨 거부, 잘린 마지막 줄, 파일 간 덮어쓰기).

### 참고: 대회 측 베이스라인
참가자용 README는 제로샷 VLM 베이스라인이 이 test 600건에서 macro-F1 0.513, 이진 F1 0.687이라고 알린다. 우리 제로샷(Qwen2.5-VL-7B)은 val에서 0.091 / 0.48이었다. 두 베이스라인은 모델, 프롬프트, 평가 데이터가 달라 직접 비교할 수 없다.

### test 추론 결과 (exp_03 어댑터, 2026-10-30)
- Kaggle 커밋 실행으로 test 600건을 추론했다. 어댑터는 exp_03의 `checkpoint-470`(첫 실행은 `checkpoint-450`도 함께 잡혀 탐색 셀이 중단돼 수정했다, 커밋 `b6aae0a`).
- 예측 600건이 전부 생성됐고(실패 0), `make_submission.py` 검증을 통과했다. 로컬에서 같은 예측으로 CSV를 다시 만들어 Kaggle 산출물과 바이트 단위로 같음을 확인했다.
- 파일: `experiments/test_submission/submission_exp03.csv`(제출본), `experiments/predictions/predictions_test_exp03.jsonl`(원 예측, git 제외).
- 추론 지연(평가 스크립트 기준): 평균 2.69초, 중앙값 2.6초, 최대 7.3초. val(평균 2.54초)과 비슷하다.
- 예측 분포: 적절 401, 불충분형 154, 파일명형 29, 무의미형 10, 장식오용형 3, 무관형 2, 중복형 1. val 정답 분포(적절 67%, 불충분형 24%)와 비슷한 모양이다. 중복형 1건, 장식오용형 3건은 매우 적어, val에서 확인한 대로 이 두 라벨은 test에서도 거의 못 잡을 가능성이 크다.
- test 점수는 정답이 없어 알 수 없다. 리더보드 채점 결과를 받으면 이 문서와 06 문서에 기록한다.

## 10. 제출 자료 (2026-10-30)

리더보드 결과제출 페이지는 CSV, 문서자료 zip, 모델자료 zip을 받는다.

| 자료 | 파일 | 상태 |
|---|---|---|
| 제출 CSV | `experiments/test_submission/submission_exp03.csv` | 준비 완료 |
| 문서자료 zip | `submission/AltEye_문서자료.zip` (설명 문서 docx + 원본 md) | 준비 완료. 원문은 `docs/report/AltEye_설명문서.md`, 변환은 `scripts/build_report_docx.py` |
| 모델자료 zip | `submission/AltEye_모델자료.zip` (142.8MB: exp_03 어댑터, 코드·설정 59개, 실행 매뉴얼, CHECKSUMS) | 준비 완료. 용량 때문에 git에는 없고 `scripts/build_model_zip.py --adapter-dir checkpoints/exp03_checkpoint-470`로 만든다. 매뉴얼 원문은 `docs/report/모델_실행_매뉴얼.md` |

설명 문서 구성: 개요, 활용 데이터, 모델 개발 방법, 실험 및 평가(한계 포함), 서비스화, 기대효과, 재현 방법. 문서의 수치는 모두 이 저장소의 05~09 문서에서 가져왔고, 평가 데이터 점수는 아직 모르므로 쓰지 않았다.

### 모델자료 zip 검증
- 어댑터는 exp_03 학습 노트북 Output의 `checkpoint-470`에서 받았다. 설정(LoRA r=16, alpha 32, 비전 블록 제외)과 텐서 392개(28층 x 7모듈 x 2)가 맞고 NaN이 없으며, 로컬에 있던 exp_02 어댑터와 해시가 달라 exp_03임을 확인했다. 로컬 백업: `checkpoints/exp03_checkpoint-470/`(git 제외).
- zip을 새 폴더에 풀어, 저장소 없이 `eval_zeroshot.py`(더미 백엔드) -> `make_submission.py`로 600행 CSV가 나오는지 확인했다(코드가 자체 완결적임). PEFT가 어댑터 설정을 읽는 것도 확인했다.
- **미검증**: 풀어낸 zip으로 실제 베이스 모델을 내려받아 GPU에서 추론하는 것. Kaggle에서 같은 어댑터와 같은 명령으로 test 추론을 한 것(제출 CSV)이 이 경로의 검증이다.

## 11. 리더보드 제출 결과 (2026-10-30)

제출 CSV(exp_03 어댑터)의 점수: 이진 F1 0.7716, macro F1 0.3667, 종합 0.5691, 11팀 중 9위. 상세 표와 val 비교는 06 문서, 원인 가설은 07 문서 11절. 이진 F1은 val과 같았고 macro F1은 val(0.618)보다 크게 낮았다.

설명 문서(`docs/report/AltEye_설명문서.md`)와 모델 매뉴얼은 제출 전 시점에 쓴 것이라 평가 데이터 점수는 포함하지 않는다. 필요하면 최종 보고서에 이 결과를 추가해야 한다.

## 12. 최종 제출본 (2026-10-30)

재제출한 `submission_exp03_imp08.csv`(exp_03 + 번호 접두 규칙)가 현재 최고 점수다: 이진 0.7775 / macro 0.4494 / 종합 0.6134(11팀 중 9위). 모델 가중치는 같고 후처리만 다르다.

**제출 자료 상태**: 문서자료 zip과 모델자료 zip은 imp_08 이전에 만든 것이라 설명 문서에 리더보드 결과와 이 후처리 규칙이 들어 있지 않다. 모델자료 zip의 매뉴얼에도 `numbered_prefix` 후처리는 없다(규칙 코드는 `postprocess.py`에 있으나 서버와 추론 스크립트의 기본 설정에서는 켜지 않는다). 마감 전에 갱신본을 다시 제출할 수 있다면 두 문서를 갱신해야 한다.

**제출 완료(2026-10-30)**: 최종 CSV(`submission_exp03_imp08.csv`), 갱신된 문서자료 zip, 모델자료 zip을 모두 제출했다. 이후 변경은 선택 사항(추가 개선, GPU 실측)이다.

## 13. 마무리 작업 (2026-10-30)

### 서버 후처리 옵션 (B2)
`serve.py --rules numbered_prefix`로 imp_08 후처리를 서버에서도 켤 수 있다. 응답의 `rules_applied`가 **실제로 라벨을 바꾼 규칙만** 알리도록 고쳤다(이전에는 라벨이 바뀌면 켜 둔 규칙을 전부 나열했다). 테스트 1건 추가(서비스 테스트 16건 통과): `filename_ext`와 `numbered_prefix`를 같이 켜고 `5페이지_오디오릴테이프 사진`을 넣으면 `numbered_prefix`만 보고되고, 편집 접미사가 있는 파일명형은 유지된다.

### GPU 실측 준비 (B1)
`notebooks/05_serve_benchmark.ipynb`(생성: `scripts/make_serve_notebook.py`)가 Kaggle T4에서 실제 모델로 서버를 띄운다. 측정 클라이언트는 `scripts/serve_benchmark.py`이고, **더미 서버로 로컬에서 검증했다**(순차 8건, 동시 3건, 오류 입력 2종 모두 정상 동작, 평가 데이터의 실제 이미지(.do 확장자, SVG 포함)가 서비스 경로를 통과함). 측정 항목: 모델 로드 시간, 첫 요청(워밍업), 순차 30건의 왕복·서버 보고 지연(p50, p95), 동시 4건의 전체 소요, 오류 입력 응답.
**아직 실행하지 않았다.** 실행 결과(`serve_benchmark.json`)가 나오면 4절 "미측정"을 채운다. 실모델 화면 스크린샷은 Kaggle에서 브라우저를 열 수 없어 이 노트북으로는 얻지 못한다. GPU가 있는 환경에서 `serve.py --backend hf`를 직접 띄워 찍어야 한다.

### 저장소 정리 (B3)
README에 결과 요약을 추가하고 디렉토리 구조와 실행 흐름을 실제 구조(service, training, experiments, submission 등)로 갱신했다. 처음 계획했던 GGUF + Ollama 경로는 수행하지 않았음을 명시했다. `TODO.md`는 완료 항목 요약, 남은 선택 작업, 하지 않은 것으로 다시 정리했다.

