# 05. 실험

**최종 수정일**: 2026-11-02
**상태**: 완료 (exp_00~exp_05, 2026-11-02. 최종 제출은 exp_05 앙상블)

## 사용 범위 확인 (04_model_selection.md 각주 반영, 정정)

VARCO-VISION-2.0(CC-BY-NC-4.0)은 비상업 목적이면 파인튜닝·배포(9단계
데모 포함) 모두 허용된다(저작자표시 필수). 이 프로젝트는 비상업 대회·
포트폴리오 목적이므로 "실험까지만 되고 서비스화 단계는 제외"라는 이전의
구분은 근거가 없어 제거한다. 정확한 조항 요약과 출처는
[docs/04_model_selection.md](04_model_selection.md)의 `[^varco-license]`
각주를 참고하고, 이 문서에서는 재인용하지 않는다.

**판단 기준(향후 상업 전환 시에만 적용)**: 이 프로젝트 결과물이 향후
상업적 용도로 전환될 가능성이 생기면, 그 시점부터는 VARCO-VISION 대신
Apache 2.0인 Qwen2.5-VL-7B-Instruct를 쓰는 쪽이 안전하다 — 비상업
대회/포트폴리오로 남아 있는 한(현재 상태) 이 판단은 적용되지 않는다.

## 실험 목록

| exp_id | 가설 | 상태 |
|---|---|---|
| [exp_00_zeroshot_baseline](../experiments/exp_00_zeroshot_baseline/) | Qwen2.5-VL-7B/VARCO-VISION-2.0-1.7B 제로샷이 대회 베이스라인(macro-F1 0.513/이진 F1 0.687)과 비슷하거나 낮을 것 | 로컬 스모크 테스트(1건, 353.6초, 정답 일치) 완료 — 전체 520건은 Kaggle GPU(`notebooks/01_zeroshot_baseline.ipynb`)로 이관 |
| [exp_01_context_ablation](../experiments/exp_01_context_ablation/) | heading_path/page_title 포함 시 무관형/불충분형 F1이 오를 것 | **완료(2026-10-08): 가설 반증** — 문맥 제거 시 macro F1 0.091→0.117, 불충분형·무관형 F1도 상승 (2-12절) |
| [imp_01_empty_alt_hint](../experiments/imp_01_empty_alt_hint/) | 빈 alt를 "의도적으로 비운 것"이라고 프롬프트에 설명하면 빈 alt 레코드의 적절 재현율이 오른다 | **실패(2026-10-08)**: 빈 alt 147건에서 적절 예측 0→2건뿐, 무관형으로 이동 ([08_improvements.md](08_improvements.md)) |
| [imp_02_empty_alt_constraint](../experiments/imp_02_empty_alt_constraint/) | 빈 alt인데 적절/불충분형이 아닌 라벨이면 적절로 보정하면 macro F1이 오른다 | 완료(오프라인): macro 0.091→0.143, binary 0.478→0.456 |
| [imp_03_filename_ext_rule](../experiments/imp_03_filename_ext_rule/) | alt에 이미지 확장자가 있으면 파일명형으로 보정 | 완료(오프라인): 파일명형 F1 0→1.0, 단 val 한 페이지 19건·테스트 0건이라 일반화 불가 |
| [imp_04_prompt_v11](../experiments/imp_04_prompt_v11/) | 시스템 프롬프트를 가이드라인 v1.1 기준으로 갱신하면 빈 alt 적절 재현율이 오르고 무관형 과다 예측이 줄어든다 | **부분 채택(2026-10-27)**: 기준 4개 중 2개 충족. 무의미형 과다 예측↓, macro 0.091→0.106, 단 빈 alt 적절 6/103·무관형 16건은 미해결 ([08_improvements.md](08_improvements.md) 6절) |
| [exp_03_class_imbalance](../experiments/exp_03_class_imbalance/) | 클래스 가중 손실이 중복형·장식오용형 F1을 올릴 것 | **구현 완료·로컬 검증, Kaggle 실행 대기** (2-23절) |
| [exp_02_qlora_finetune](../experiments/exp_02_qlora_finetune/) | QLoRA 파인튜닝이 제로샷 대비 macro-F1/이진 F1을 올릴 것 | **완료, 사전 기준 4개 모두 충족** (binary 0.752 / macro 0.556, 2-21절) |

모든 실험은 `alteye.metrics.scoring.competition_score()`로 채점해
**binary F1 / macro F1(7class) / weighted score / 라벨별 F1**을 동일한
형식으로 저장한다(02_eda.md 1절 "라벨별 F1을 항상 함께 보고" 요구사항을
`per_label_f1`로 구현, `src/alteye/metrics/scoring.py`). 6단계(성능
비교)에서 이 표를 그대로 누적한다.

## 1. 구현한 것

- **프롬프트**: `configs/prompts/system_instructions.md`(7범주 판정 기준을
  `data/raw/docs/라벨링-가이드라인-v0.8.md` 원문에서 압축) +
  `src/alteye/consistency/prompts.py:build_user_prompt()`. 04_model_selection.md
  2-3절 설계대로 역할 분류기 힌트(`HeuristicRoleClassifier` 출력), 패턴
  플래그(`has_filename_pattern`/`has_repeated_char_pattern`), heading_path
  최상위 카테고리를 프롬프트에 주입한다. 모두 "참고용 힌트"로만 넣고
  최종 판정은 모델이 직접 하게 한다 — 03_preprocessing.md에서 kogl_marker
  하드 규칙이 역효과였던 사례를 반복하지 않기 위함.
- **응답 파싱**: `src/alteye/consistency/parsing.py:parse_judge_response()`.
  JSON 우선 파싱 → 실패 시 라벨 우선순위(가이드라인 3-2절: 파일명형 >
  무관형 > 무의미형 > 장식오용형 > 중복형 > 불충분형) 순으로 텍스트
  스캔 → 그래도 실패하면 불충분형(부적절 6유형 중 최빈值)을 기본값으로
  반환. "적절"을 기본값으로 쓰지 않는 이유는 파싱 실패를 이진 F1에서
  유리한 방향으로 슬쩍 넘기지 않기 위함.
- **백엔드 2종, 동일 `ConsistencyJudge` 인터페이스**:
  - `src/alteye/models/ollama_backend.py: OllamaVLMJudge` — Qwen2.5-VL용.
    `configs/model.yaml`의 `ollama_model_name`(파인튜닝 완료 후 등록될
    이름)과는 별도로, 제로샷 평가는 원본 `qwen2.5vl:7b`를 그대로 쓴다.
  - `src/alteye/models/hf_backend.py: HFVLMJudge` — VARCO-VISION-2.0용.
    Ollama 공식 라이브러리에 VARCO GGUF가 없어(`ollama.com/search?q=varco`,
    2026-09-20 확인) transformers `AutoModelForImageTextToText`로 직접
    로드한다.
  - 둘 다 `images_dir`(3단계 전처리 산출물, 표준화된 확장자)을 우선
    쓰고 없으면 `raw_images_dir`로 폴백한다
    (`image_io.resolve_processed_image_path` 신규 추가).
- **`scripts/eval_zeroshot.py`**: `--backend {dummy,ollama,hf}`,
  `--processed-images-dir`/`--raw-images-dir`, `--no-context`(exp_01용)
  플래그 추가.
- **`scripts/make_val_subset.py`**(신규): 3단계 산출물의 `split=val`
  배정을 이용해 원본 `data/raw/train/records.jsonl`(문맥 필드 전체
  포함)에서 val 레코드만 추려낸다 — `records_processed.jsonl`에는
  프롬프트에 필요한 page_title/context_text/heading_path/link_dest가
  없어(03_preprocessing.md `build_processed_record`) 원본을 그대로
  필터링하는 방식을 썼다.

## 2. 실행 환경 제약 (실측으로 확인한 것)

- 로컬 개발 환경은 **CPU 전용**이다(`torch.cuda.is_available() ==
  False`, 2026-09-20 확인). QLoRA 파인튜닝(exp_02/exp_03)은 애초
  로컬에서 불가능하고 GPU가 필요하다는 프로젝트 원칙(README,
  `configs/qlora.yaml` 주석)과 일치한다. 실행 플랫폼은 Kaggle
  Notebook으로 확정했다(2026-09-20, 사용자 결정 — 세션당 GPU 무료
  제공 + 주당 30시간 할당량).
- **제로샷 평가도 로컬 CPU로는 비현실적임을 실측으로 확인했다.**
  `qwen2.5vl:7b`(Ollama, 6.0GB)를 다운로드해 val 1건을 전체 파이프라인
  (프롬프트 조립+이미지+모델 호출+파싱+채점)으로 실행한 결과 353.6초가
  걸렸다(모델은 이미 로드된 상태, 순수 추론 시간). 예측 라벨은 정답과
  일치해 코드 경로 자체는 정상임을 확인했지만, 520건 전체면 약
  51시간이 걸려 로컬에서는 진행하지 않기로 했다(사용자 확인,
  2026-09-20). 상세: `experiments/exp_00_zeroshot_baseline/results.md`.
- **결정**: 전체 520건 정량 평가(exp_00/exp_01)는 exp_02(QLoRA)와
  동일하게 Kaggle Notebook T4 GPU에서 `notebooks/01_zeroshot_baseline.ipynb`로
  실행한다. 이 노트북은 `HFVLMJudge`(transformers, `--load-in-4bit`)를
  GPU에서 쓰고, Qwen2.5-VL-7B와 VARCO-VISION-2.0-1.7B 둘 다 같은
  방식으로 돌린다(VARCO는 애초 Ollama GGUF가 없어 HF 백엔드가
  유일한 경로였으므로 일관성도 좋아졌다).
- 로컬 CPU는 앞으로도 **파이프라인 배선 검증용 소규모 스모크 테스트**
  용도로만 쓴다 — 코드가 도는지 확인하는 용도지, 정량 결과 산출용이
  아니다.

## 2-1. Kaggle 데이터 경로 정비 (2026-09-24)

실제 Kaggle Dataset 구조가 노트북의 가정(`/kaggle/input/alteye-koaltq/raw/...`,
`processed/` 포함)과 달라 두 노트북 모두 그대로는 실행이 안 되는 상태였다.

| 가정했던 것 | 실제 | 조치 |
|---|---|---|
| `/kaggle/input/alteye-koaltq/raw/train/` | `/kaggle/input/datasets/zynxquzo/alteye-data/koaltq_train/koaltq_train/` (한 겹 중첩) | `DATA_ROOT`/`TRAIN_DIR`/`TEST_DIR` 세 변수에서 모든 경로 파생 |
| `records.jsonl` | `records.csv`만 존재 | 로더에 CSV 경로 추가, JSONL과 전수 동일 확인 (03_preprocessing.md 6절) |
| `processed/`(전처리 산출물) 포함 | 없음 | 노트북 1-2절에서 `preprocess_data.py`를 `/kaggle/working/processed/`로 재실행 (로컬 기준 약 20초), md5로 로컬과 같은 분할인지 확인 |
| `!python scripts/...`가 alteye를 import | `PYTHONPATH` 미설정이라 서브프로세스에서 import 실패했을 것 | 경로 셀에서 `os.environ["PYTHONPATH"]` 설정 |
| — | SVG 래스터화에 `resvg-py` 필요 | pip 설치 목록에 추가 |

**로컬 시뮬레이션 검증**: scratch 폴더에 Kaggle과 같은 중첩 구조(CSV만,
processed 없음)를 만들고 `notebooks/01`의 코드 셀을 순서대로 IPython으로
실행(모델만 `--backend dummy`로 대체). 데이터 점검 → 전처리(md5 일치) →
val 520건 → 10건 스모크 → 요약 셀까지 에러 없이 통과했다. 10건 스모크 세트는
JSONL 입력으로 만든 것과 파일 단위로 동일하다. `notebooks/02`는 데이터 로드
셀(train 1,880 / val 520)까지 통과. 실제 GPU 추론(Qwen2.5-VL) 동작은 Kaggle에서
3절 실행으로 확인해야 한다.

## 2-2. private 레포 clone 인증 (2026-09-24)

GitHub 레포 `zynxquzo/AltEye`가 private이라 두 노트북 1절의 인증 없는
`git clone`이 멈췄다. Kaggle Secrets에 `GITHUB_TOKEN`(PAT)을 등록하고, 1절
경로 셀에서 `_clone_private_repo()`로 clone한다.

- **토큰을 URL(`https://<token>@github.com/...`)에 넣지 않는다.** 그렇게 하면
  `REPO_DIR/.git/config`의 remote URL에 토큰이 평문으로 남는다. 그런데
  `REPO_DIR`이 `/kaggle/working/alteye`라서 Save Version 때 Output에 그대로 보존된다.
- 대신 `GIT_CONFIG_COUNT`/`GIT_CONFIG_KEY_0`/`GIT_CONFIG_VALUE_0` 환경변수로
  `http.https://github.com/.extraHeader: Authorization: Basic ...`를 **그 git
  프로세스 하나에만** 넘긴다. 이 값은 디스크에도, 명령행(argv)에도 남지 않는다.
- 토큰은 함수 지역변수로만 다루고 print/return하지 않는다. clone이 실패하면
  git 출력에서 토큰과 base64 값을 `***`로 가린 뒤에만 에러로 보여준다. 성공하면
  `.git/config`에 토큰이 없는지 assert로 확인하고 `clone OK`만 출력한다.
- 노트북 파일(.ipynb)에는 저장된 출력 셀이 없다(0개 확인).

**Commit 후 사용자가 확인할 것**: Kaggle Notebook의 Secrets 패널에서
`GITHUB_TOKEN`을 이 노트북에 attach해야 Save & Run All 실행에서도 읽힌다.
커밋된 버전의 Log/출력에 `clone OK`만 있고, 토큰 문자열(`ghp_`/`github_pat_`로
시작)이 없는지 확인한다.

## 2-3. Kaggle `make_val_subset.py` BOM 에러 (2026-09-26)

**증상**: Kaggle 2절 `make_val_subset.py`에서
`JSONDecodeError: Unexpected UTF-8 BOM (decode using utf-8-sig): line 1 column 1`.

**원인**: 처음에는 전처리 산출물 `records_processed.jsonl`에 BOM이 남았다고
추정했지만, 그게 아니었다. Kaggle은 GitHub의 **마지막 커밋(`b655449`)**을 clone한다.
그런데 CSV 입력 지원(2-1절: `iter_raw_rows`, `make_val_subset.py`의
`--raw-records` CSV 처리)은 **로컬에만 있고 아직 커밋·push되지 않은 상태**였다.
커밋된 `make_val_subset.py`는 `--raw-records`(Kaggle에서는 `records.csv`)를
JSONL로 가정하고 줄마다 `json.loads`를 했다. 그래서 BOM(`ef bb bf`)으로 시작하는
CSV 첫 줄에서 실패한 것이다. 로컬에서 커밋 버전으로 같은 에러를 재현했고, 현재
작업 트리 버전은 같은 입력으로 val 520건을 정상 출력했다(출력 BOM 없음).

**조치**:
1. 전처리의 CSV 읽기는 이미 `utf-8-sig`(loader), 쓰기는 BOM 없는 `utf-8`이었다.
   따라서 전처리 코드는 수정할 필요가 없었다.
2. 방어용으로 JSONL 읽기도 `utf-8-sig`로 통일했다(03_preprocessing.md 6절 인코딩 규칙).
   BOM을 붙인 `records_processed.jsonl`로 돌려도 BOM 없는 입력과 출력이 바이트 단위로 같았다.
3. **로컬 변경사항을 커밋·push해야 Kaggle에 반영된다.** 그 뒤 Kaggle에서는
   이미 clone된 `/kaggle/working/alteye`가 옛 코드이므로 세션을 재시작(Factory reset)하거나
   `!rm -rf /kaggle/working/alteye /kaggle/working/processed`로 지우고 1절부터 다시 실행한다.
   `/kaggle/working/processed/`는 옛 코드로 만들어졌을 수 있으므로 `preprocess_data.py`
   셀(1-2절)도 다시 돌리고 md5 일치를 확인한다.

## 2-4. Kaggle `eval_zeroshot.py` `No module named 'ollama'` (2026-09-26)

**증상**: 3절 10건 스모크에서 `--backend hf`로 실행했는데
`alteye.models.ollama_backend`의 `import ollama`에서 `ModuleNotFoundError`가 났다.

**원인**: `alteye/models/__init__.py`와 `eval_zeroshot.py`가 dummy/hf/ollama 백엔드를
**모두 top-level에서 import**했다. 그래서 선택한 백엔드와 상관없이 `ollama` 패키지가
필요했다. 로컬에는 ollama가 설치돼 있어 드러나지 않았고, Kaggle에는 없다.

**조치**: 백엔드는 선택된 것만 import한다.
- `eval_zeroshot.py`: `build_judge()`의 각 분기 안에서 해당 백엔드를 import한다.
- `alteye.models`: `RandomJudge`만 바로 import하고, `HFVLMJudge`/`OllamaVLMJudge`는
  모듈 `__getattr__`로 접근할 때 import한다(기존 `from alteye.models import X` 호환).
- **대안**: Kaggle pip 목록에 `ollama`를 추가하는 방법도 있었다. 하지만 쓰지 않는
  의존성을 설치하는 것이고, 다음에 다른 백엔드 의존성이 없을 때 같은 문제가 반복된다.
  그래서 import 구조를 고쳤다.
- **검증**: `sys.modules["ollama"] = None`으로 미설치 상태를 흉내 낸 뒤
  `alteye.models`·`hf_backend` import와 `--backend dummy` 평가가 통과하는지 확인했다.

## 2-5. Kaggle T4 CUDA OOM — 대형 이미지 (2026-09-26)

**증상**: 4절 전체 520건 실행(Qwen2.5-VL-7B, `--load-in-4bit`)에서 1번째 레코드는
5.2초에 정상 처리됐다. 2번째 레코드에서 다음 에러가 났다:
`torch.OutOfMemoryError: Tried to allocate 9.02 GiB. GPU 0 has a total capacity of 14.56 GiB of which 6.12 GiB is free`.

**가설 → 검증**: 이미지 해상도 때문이라고 보고 val 순서(`make_val_subset.py`, 셔플 없음)대로
원본 해상도를 확인했다.

| 순서 | record_id | 해상도 | 픽셀 수 | Kaggle 결과 |
|---|---|---|---|---|
| 1 | `r4b095a173e` | 54×54 | 2,916 | 성공 5.2초 |
| 2 | `r00737652af` | 3000×2000 | 6,000,000 | **OOM** |

Qwen2.5-VL은 이미지를 28×28px당 비전 토큰 1개로 바꾼다. 기본 `max_pixels`는 12.8MP다.
그래서 6.0MP 이미지는 약 7,600개 토큰이 되고, 54×54 이미지는 최소 크기 수준의 토큰만 쓴다.
두 레코드는 프롬프트 텍스트 길이가 비슷하다. 차이가 나는 변수는 이미지 크기뿐이므로 가설과 맞는다.
(9.02GiB가 정확히 어느 연산에서 필요했는지는 traceback 전체를 보지 않아 확정하지 않았다.)
val 전체로 보면 긴 변 >768px 이미지가 80건(15.4%), 1MP 초과가 34건, 12.8MP 초과가 3건이다
(최대 4961×7016, 34.8MP). 수정하지 않으면 520건 중 수십 번 같은 OOM이 반복된다는 뜻이다.

**조치** (`src/alteye/models/hf_backend.py`, `scripts/eval_zeroshot.py`):
1. **입력 이미지 긴 변 상한 768px**(`--max-image-side`, 기본값은 `configs/model.yaml`
   `max_image_side: 768`과 같다). 종횡비는 보존하고 확대는 하지 않는다(`Image.thumbnail`, LANCZOS).
   이렇게 하면 이미지당 비전 토큰이 약 750개 이하로 묶인다.
   - **대안: 프로세서 `min_pixels`/`max_pixels`**. Qwen 전용이다. VARCO-VISION(LLaVA-OneVision
     계열)은 다른 프로세서라 같은 제한이 걸리지 않는다. transformers 버전마다 키도 다르다.
     PIL 단계 리사이즈는 두 모델에 같은 입력을 주므로 exp_00의 모델 비교 조건이 같아진다.
     그래서 이 방식을 택했다.
   - **대안: 1024px**. 긴 변 >1024는 45건이라 영향 범위는 조금 줄어든다. 하지만 config에
     이미 768이 정해져 있었고, T4 여유와 속도를 우선했다. 768로 성능이 부족하다는 근거가
     오류 분석(7단계)에서 나오면 그때 1024로 올려 비교한다.
2. **레코드마다 메모리 정리**: `judge()`가 끝날 때(성공/실패 무관) `gc.collect()`와
   `torch.cuda.empty_cache()`를 호출한다. 메인 루프가 아니라 백엔드에 넣은 이유는
   ollama/dummy 백엔드가 torch에 의존하지 않게 하기 위해서다.
3. **OOM 1회 재시도**: 그래도 OOM이 나면 절반 크기(384px)로 한 번만 재시도한다. 재시도는 `except` 블록
   밖에서 한다. `except` 안에서는 traceback이 실패한 프레임의 텐서를 붙잡고 있어서
   `empty_cache()`로도 VRAM이 반환되지 않는다.
4. **`max_new_tokens=200` 확인 — 유지**. 응답은 JSON(`label` + 1문장 `rationale`)이라 200이면
   충분하다. KV 캐시는 토큰당 약 56KB(28층 × KV헤드 4 × 128차원 × K/V × fp16)라 200토큰이어도
   약 11MB다. OOM 원인이 아니다.
5. **재개(resume)**: 기존 `eval_zeroshot.py`는 `--output`을 `"w"`로 열었다. 그래서 재실행하면
   이전 결과가 **지워졌다**. 이제 `--output`에 이미 있는 `record_id`는 건너뛰고 append한다.
   쓰는 도중 죽어서 잘린 마지막 줄은 버리고 그 레코드를 다시 처리한다. 채점은 기존 예측과
   새 예측을 합쳐서 한다. 처음부터 다시 돌리려면 `--overwrite`를 쓴다. 전부 처리된 상태면
   모델을 로드하지 않고 바로 채점한다.
6. hf + cuda 실행이 끝나면 `[VRAM] 이번 실행 최대 할당량 X.XXGiB`를 출력한다(스모크 판정용).

**스모크 세트 교체**: 노트북 3절의 10건 랜덤 샘플(seed=0)은 최대 1.17MP라 OOM을
재현하지 못한다. 그래서 3-1절에 **픽셀 수 상위 10건** 세트를 추가했다
(`make_val_subset.py --largest-images 10 --images-dir ...`, `r00737652af` 포함).

**로컬 검증(CPU, GPU 없음 — 실제 VRAM 수치는 Kaggle에서 확인해야 함)**:
- 상위 10건 세트: JSONL 입력과 CSV 입력(Kaggle과 같은 조건)의 출력이 바이트 단위로 같다.
- 모델을 스텁으로 바꿔 `judge()`를 실행했다. 10건 모두 긴 변 768로 줄었다(예: 4961×7016 → 543×768,
  724×10224 → 54×768). OOM을 강제로 낸 레코드는 384×256으로 1회 재시도해 결과를 반환했다.
- 재개: dummy 백엔드로 10건을 처리한 파일을 "3건 + 잘린 4번째 줄"로 잘라 재실행했다. 3건을 건너뛰고
  4~10번을 처리해 유효 10건, 중복 0건이 됐다. 전부 끝난 상태에서 다시 실행하면 0건을 처리하고,
  `--overwrite`는 10건으로 새로 썼다.
- `pytest` 15건 통과.

**Kaggle에서 확인할 것 (다음 업데이트에서 결과 기록)**: 노트북 3-1절에서 10/10건 예측,
`[OOM]` 로그 0건, `[VRAM]` 최대 할당량이 14.56GiB보다 충분히 작은지 본다. 통과하면 4절을 재개한다.
이미 기록된 1건(54×54)은 768px 미만이라 리사이즈 전후 입력이 같다. 그래서 `--overwrite` 없이 재개해도 된다.
**실험 조건 변경 기록**: exp_00의 모든 Qwen/VARCO 결과는 "긴 변 768px 상한" 조건에서 나온 값이다
(`experiments/exp_00_zeroshot_baseline/config.yaml`의 `max_image_side`).

## 2-6. Kaggle 4절 재실행: 53번째 레코드 OOM + val 52건 전부 "무의미형" (2026-09-26)

**증상**: 2-5절 조치(768px 상한, 레코드별 정리, OOM 1회 재시도, 재개)를 반영한 뒤
4절 전체 실행을 다시 돌렸다. 이번에는 53번째 레코드(`r00d1033681`)에서 384px
재시도까지 실패하며 OOM이 났다. 더 심각한 문제는 그 이전 52건이 **전부**
"무의미형"으로 나왔다는 점이다 — 학습셋 실제 분포상 무의미형은 22/2400건(1% 미만)인
지배적 소수 클래스라, val 52건이 전부 같은 라벨이면 정상적인 판정이 아니라 파이프라인
어딘가가 고장났다는 신호다. 사용자가 두 가지를 지시했다: (1) 레코드마다 VRAM 기준선이
계속 올라가는지(누적 메모리 누수 의심), (2) 라벨이 왜 한 종류로만 쏠리는지.

**메모리 조사 결과**: `HFVLMJudge._generate()`/`judge()`를 다시 읽었다.
`torch.no_grad()`로 `generate()`를 감싸고 있고, 입력/출력 텐서(`inputs`,
`output_ids`, `generated`)는 전부 `judge()`/`_generate()`의 지역 변수이며 `self`에
저장하거나 리스트에 계속 append하는 코드가 없다 — 인스턴스에 텐서가 누적될 코드
경로는 없다. 다만 레코드마다 이미지 해상도(=비전 토큰 수)가 달라 CUDA 캐싱 할당자의
**예약(reserved) 메모리가 파편화**되어 실제 필요량보다 여유분이 계속 늘어날 가능성은
남는다(코드 리뷰만으로는 확정 불가 — Kaggle에서 레코드별 `torch.cuda.memory_reserved()`
추이를 봐야 확정된다). 확정된 버그는 아니지만 대량 실행에서 비용이 낮고 되돌리기 쉬운
완화책이라 다음을 추가했다:
- `_free_memory()`에 `torch.cuda.synchronize()`를 `empty_cache()` 앞에 추가(비동기
  커널이 끝나기 전에 캐시를 비우면 완전히 회수되지 않을 수 있어서).
- `HFVLMJudge.close()`: 모델/프로세서를 내리고 캐시를 비운다.
- `eval_zeroshot.py --reload-every N`: N건마다 `close()` 후 모델을 다시 로드해
  예약 메모리를 원점으로 되돌린다(hf+cuda 조합에서만 동작, 기본값 0=비활성화).
  이번 사고가 파편화 때문인지는 노트북 3-2절 진단(60건, `--reload-every 25`)의
  `[VRAM]` 로그로 확인한다.

**라벨 편향 조사 결과 — 파싱 버그를 하나 찾아 고침**: `parse_judge_response`
(`src/alteye/consistency/parsing.py`)가 `re.compile(r"\{.*\}", re.DOTALL)`로 텍스트에서
"첫 `{`부터 마지막 `}`까지"를 통째로 잘라 `json.loads`하고 있었다. 그런데 시스템
프롬프트(`configs/prompts/system_instructions.md`) 끝부분에 출력 형식 예시로
`{"label": "<7종 라벨 중 정확히 하나>", "rationale": "<판정 근거 한 문장>"}`가 그대로
박혀 있다. 모델이 (양자화로 인한 instruction-following 저하, 또는 다른 이유로) 이
예시를 답변과 함께 반복하면, 예시의 `{`부터 실제 답변의 `}`까지가 하나의 구간으로
합쳐져 `json.loads`가 통째로 실패하고 텍스트 스캔 폴백으로 넘어간다. 텍스트 스캔은
`_LABEL_SCAN_ORDER`(파일명형 > 무관형 > 무의미형 > ...) 순서로 "라벨 문자열이 텍스트
어디에든 있는지"만 보므로, 시스템 프롬프트의 라벨 정의 문구(적절 다음이 무의미형,
그다음이 파일명형 순으로 등장)를 모델이 일부만 반복해도(특히 `max_new_tokens=200`
한도 안에서 앞쪽 정의만 반복하고 끝나면) 매번 같은 라벨로 수렴할 수 있다 — 52건 전부
"무의미형"이 나온 정황과 들어맞는 유력한 가설이다.
- **조치**: `_iter_json_objects()`로 교체했다. `text` 안의 모든 `{` 위치에서
  `json.JSONDecoder.raw_decode`로 독립적으로 디코드를 시도해, **성공하는 JSON
  객체를 순서대로** 낸다. 앞쪽에 예시/잘못된 JSON이 섞여 있어도 그 자체로는
  디코드에 실패하거나(중첩 오류) 유효한 라벨 값을 못 찾으므로 건너뛰고, 뒤쪽의
  실제 답변 JSON을 찾아낸다. `tests/test_parsing.py`에 이 시나리오(예시 placeholder +
  실제 답변이 한 응답에 섞인 경우)를 포함해 5개 케이스로 회귀 테스트를 추가했다.
- **단, 이것이 유일한 원인인지는 미확정이다.** 실제 Kaggle 실행에서 모델이 정확히
  무엇을 반환했는지 원본 텍스트를 본 적이 없다(이전 실행은 파싱 결과만 저장했다).
  그래서 `HFVLMJudge`에 `--raw-response-log`(모델 원본 응답을 record_id별로 JSONL에
  기록)와 `--debug-image-dir`(리사이즈 후 실제 입력 이미지를 파일로 저장)을 추가했다.
  이미지 파이프라인(리사이즈, alt 종횡비)과 프롬프트의 이미지 토큰 삽입
  (`{"type": "image"}` → `apply_chat_template`가 `<|vision_start|><|image_pad|><|vision_end|>`로
  치환, `Qwen2VLProcessor.__call__`이 실제 비전 토큰 수만큼 재치환)은 코드 리뷰로
  표준적인 사용법과 일치함을 확인했으나(HF `transformers==4.57.6` 소스 대조), 실제
  GPU 없이는 end-to-end로 검증할 수 없다.

**다음 Kaggle 실행에서 할 것 (노트북 3-2절 신설)**: 4절(520건) 전체를 바로 재개하지
않고, `val_only.jsonl` 앞 60건(53번째 레코드 포함, 4절과 같은 순서)을
`--raw-response-log`/`--debug-image-dir`/`--reload-every 25`를 켜고 먼저 돌린다.
- 라벨 분포가 여러 종류로 나오면(위 파싱 수정으로 해결) 4절을 재개한다.
- 여전히 한 라벨로 쏠리면 `--raw-response-log` 파일을 열어 모델이 실제로 뭐라고
  답했는지 확인하고 사용자에게 보고한다(예: 정말 시스템 프롬프트를 반복하는지,
  이미지를 인식은 하는지 등 — 그 내용에 따라 다음 조치가 달라진다).
- `--debug-image-dir`에 저장된 이미지를 열어 리사이즈된 이미지가 실제로 정상적으로
  보이는지 확인한다.
- `[VRAM]` 최대치를 이전 실행과 비교해 `--reload-every`가 도움이 되는지 확인한다.

**이미 처리된 52건 처리**: `--output` 재개 로직(2-5절 5번)이 그대로 적용된다.
52건의 예측이 이번 파싱 수정 전 코드로 나온 값이라 잘못됐을 수 있으므로, 4절을
재개하기 전에 **`predictions_qwen25vl.jsonl`에서 이미 기록된 52건을 지우고(또는
백업 후 삭제) 새 코드로 다시 처리해야 한다** — `--output` 재개는 record_id 단위로
건너뛰므로, 잘못된 라벨이 남아 있으면 그대로 유지된 채 53번째부터만 이어진다.

**로컬 검증(GPU 없음)**: `pytest`(20건, `test_parsing.py` 5건 추가) 통과.
`parse_judge_response`가 예시 placeholder + 실제 답변이 섞인 텍스트에서 실제 답변만
뽑아내는지, 순수 텍스트 스캔 폴백/완전 실패 기본값이 그대로 동작하는지 확인했다.
`HFVLMJudge`/`eval_zeroshot.py`의 새 인자(`raw_response_log`, `debug_image_dir`,
`--reload-every`)는 실제 GPU 모델 없이는 end-to-end 검증이 불가능하다 — 다음
Kaggle 실행에서 확인해야 한다.

## 2-7. 메모리 누적 추가 증거 — 3-1절 재실행에서 7번째 이미지 OOM (2026-09-26)

**증상**: 위 조치를 담은 코드로 노트북 3-1절(해상도 상위 10건)을 다시 돌렸다(아직
`--reload-every`를 켜기 전 버전). 1~6번째는 정상 처리됐는데, 7번째 `r36f5a82429`가
768px 시도와 384px 재시도 모두 실패했다. 이때 에러 메시지가 `13.54 GiB is allocated
by PyTorch, and 500.37 MiB is reserved by PyTorch but unallocated`였다 — **캐시가
아니라 실제 사용 중인(allocated) 메모리가 6~7건만 처리한 시점에 13.5GiB에 달했고,
예약-미사용(파편화) 메모리는 500MiB뿐**이었다. 이는 "레코드마다 다른 이미지 크기가
CUDA 할당자를 파편화시킨다"는 2-6절의 가설과 맞지 않는다(파편화라면 reserved-미사용이
커야 한다). 오히려 **실제로 살아있는 텐서/참조가 호출 사이에 누적**되고 있다는 증거에
가깝다. `judge()`/`_generate()` 코드 리뷰로는 원인이 되는 참조 보유 지점을 찾지
못했다 — 둘 다 지역 변수만 쓰고 `self`에 저장하지 않는다.

**조치 (원인 확정 전 완화책 2가지)**:
1. `os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")`를
   노트북 1절(torch/CUDA 초기화 전, import 직후)에 추가했다. PyTorch OOM 메시지가
   직접 권장하는 설정이며, `!python ...` 서브프로세스도 커널 환경을 상속하므로
   `eval_zeroshot.py` 실행에도 적용된다.
2. 노트북 3-1절 실행 커맨드에 `--reload-every 1 --overwrite`를 추가했다. 매 레코드
   처리 직전에 모델을 완전히 내렸다가 다시 로드하므로, 이전 기록이 정말 **누적**
   때문인지 아니면 **이 이미지 한 장이 신선한 모델에서도 원래 14.56GiB를 넘는지**를
   이번 실행으로 구별할 수 있다. `--reload-every 1`은 매 레코드 모델을 재로드해
   느리므로(10건 한정 스트레스 테스트에만 씀), 3-2절(60건) 진단은 여전히
   `--reload-every 25`를 쓴다.

**확인할 것**: 3-1절을 `--reload-every 1 --overwrite`로 재실행해 (a) 7번째
`r36f5a82429`가 그래도 OOM이면 → 이미지 자체 문제(예: 극단적 종횡비로 리사이즈 후에도
비전 토큰이 예상보다 많음)로 좁혀지고, `max_image_side`를 더 낮추거나 종횡비 상한을
따로 둬야 한다. (b) 통과하면 → 누적이 맞고, 3-2/4절도 `--reload-every`를 반드시 켜야
한다.

## 2-8. 결론: 메모리 누적 아님, 레코드별 bitsandbytes 느린 폴백 커널 (2026-09-26)

**결과**: 2-7절의 확인 실험(`--reload-every 1 --overwrite`, 매 레코드 직전 모델
완전 재로드)을 실행했다. `[RELOAD]` 로그가 매 레코드 앞에 정상적으로 찍혔는데도
**7번째 `r36f5a82429`가 여전히 384px 재시도까지 OOM**이었다(`13.52 GiB allocated`,
직전 실행의 `13.54 GiB`와 사실상 동일). 이걸로 **레코드 간 메모리 누적 가설은
기각**됐다 — 완전히 신선한 모델 기준으로도 이 레코드 하나가 실패한다.

**새 단서**: OOM 직전에 이 경고가 떴다(다른 9건에서는 안 떴다):
```
UserWarning: inner dimension (3420) is not aligned for fast kernel with blocksize=64,
falling back to slower implementation.
```
bitsandbytes 4bit 커널이 이 레코드의 시퀀스 길이(inner dimension)가 64의 배수로
정렬되지 않아 **메모리를 훨씬 더 쓰는 느린 폴백 경로**로 전환했다. 이미지를
384px까지 줄여도 실패한 이유가 설명된다 — 문제가 "이미지가 크다"가 아니라
"이 레코드의 프롬프트+이미지 조합 시퀀스 길이가 하필 정렬이 안 맞는 값"이라는
뜻이다. 다른 레코드도 시퀀스 길이에 따라 같은 폴백을 언제든 탈 수 있다.

**조치** (`src/alteye/models/hf_backend.py` `judge()`): 1회 재시도(768→384)로
끝내던 걸 **`oom_retry_floor`(기본 64px) 밑으로 내려갈 때까지 계속 절반씩 줄이며
재시도**하는 사다리로 바꿨다. 정렬 문제 자체를 고치는 건 아니지만(원인은
bitsandbytes 내부 커널 선택 로직), 이미지를 더 줄이면 시퀀스 길이가 바뀌어 폴백
경로에서도 메모리 요구량이 줄어들 가능성이 높고, 값싸고 되돌리기 쉬운 완화책이라
채택했다. floor 밑으로도 실패하면 그 레코드만 포기하고 예외를 올린다(`--output`
재개로 다음 레코드부터 계속 진행됨).

**로컬 검증(GPU 없음)**: `tests/test_hf_backend_retry.py` 추가(3건) — `_generate`를
스텁으로 바꿔 (1) 첫 시도 성공 시 재시도 없음, (2) OOM을 흉내 내 768→384→192로
정확히 절반씩 줄어들며 성공하는지, (3) floor(64) 밑으로 내려가면 포기하고
`RuntimeError`를 올리는지 확인했다. `pytest` 23건 전부 통과. 실제 bitsandbytes
폴백 경로가 이 완화책으로 회피되는지는 Kaggle 재실행에서 확인해야 한다.

## 2-9. 재시도 사다리도 실패 — 이미지 크기가 원인이 아님, 레코드 단위 실패 허용으로 전환 (2026-09-27)

**결과**: 2-8절 재시도 사다리(`oom_retry_floor`)를 Kaggle에서 실행했다.
`r36f5a82429`가 768→384→192→96px까지 4단계 전부 실패했고, **96px(비전 토큰이
거의 없는 크기)에서도 여전히 13.6GiB대로 OOM**이었다. 이걸로 **이미지 해상도가
이 레코드 OOM의 원인이 아님이 확정**됐다 — 이미지를 아무리 줄여도 실패 크기가
똑같다는 건, 2-8절에서 본 `inner dimension (3420)` 정렬 문제가 비전 토큰이 아니라
**텍스트 시퀀스(시스템 프롬프트+문맥+alt_text 등, 이미지 리사이즈와 무관하게
고정)** 쪽에서 온다는 뜻이다. 이 레코드의 정확한 원인(텍스트 필드 중 무엇이
비정상적인지)은 아직 특정하지 못했다 — 이미지 크기를 바꾸는 접근으로는 더 조사할
방법이 없다.

**조치 방향 전환**: 이 레코드 하나의 근본 원인을 계속 파는 대신, **520건 규모
배치 실행이 레코드 하나의 반복 실패로 전체가 죽지 않게** 만드는 쪽으로
우선순위를 바꿨다(`scripts/eval_zeroshot.py`). 지금까지는 재시도까지 다
실패하면 스크립트 전체가 죽어서 사람이 재실행해야 이어졌는데, 이런 레코드가
520건 안에 몇 개 더 있으면 무인 실행이 불가능하다.
- 메인 루프에서 `judge.judge(record, role)` 호출을 레코드 단위로
  `try/except Exception`으로 감쌌다. 실패하면 `[FAIL] {record_id}: {메시지}`를
  출력하고, `--output`이 있으면 `<output>.failures.jsonl`에 `record_id`+에러
  메시지를 남긴 뒤 **다음 레코드로 계속 진행**한다. 실패한 레코드는
  `predictions`에 안 들어가므로 다음 재개 실행에서 다시 시도된다(계속 실패하는
  레코드면 매번 스킵되고 결과에는 빠진 채로 나머지가 끝난다 — 채점 시 "정답은
  있는데 예측이 없는" 레코드로 처리됨, `main()`의 `labeled` 필터 참고).
  hf+cuda 조합이면 실패 직후 모델을 통째로 재로드해(`judge.close()` +
  `build_judge(args)`), 실패한 레코드가 남긴 상태(OOM 재시도 사다리 도중 등)가
  다음 레코드로 넘어가지 않게 했다.
- 실행 끝에 `[요약] N건 실패 (건너뜀). 상세: <path>`를 출력해 실패 건수를
  한눈에 보게 했다.

**로컬 검증(GPU 없음)**: dummy 백엔드로 5건 중 2번째를 강제로 예외 발생시키는
스크립트를 만들어, 나머지 4건이 정상 처리되고(`--output`에 4줄), 실패한 1건이
`.failures.jsonl`에 기록되며, 스크립트가 끝까지(채점 단계까지) 정상 종료되는
걸 확인했다. `pytest` 23건 전부 통과(회귀 없음).

**여전히 미해결**: `r36f5a82429`가 왜 텍스트 시퀀스 길이 관점에서 문제가 되는지는
모른다. 이번 조치로 이 레코드가 있어도 520건 전체 실행은 끝까지 갈 수 있게
됐지만, 이 레코드 자체의 예측은 계속 빠질 것이다 — Kaggle 실행 후
`.failures.jsonl`을 열어 몇 건이 실패했는지, 어떤 레코드들인지 확인하고
(context_text/heading_path/alt_text 길이 등을 비교해) 필요하면 별도로 조사한다.

## 2-10. 근본 원인 확정: `page_title`에 스크레이핑 잔재(2만~4만자) — 정리 필터 추가 (2026-09-27)

**증상**: 2-9절 조치 후 노트북 3-2절(60건 진단)을 실행하니 53/60건이 정상
처리됐고(라벨 분포도 다양하게 나와 2-6절 파싱 버그 수정이 유효함을 확인),
`.failures.jsonl`에 실패 7건이 남았다: `r00d1033681`, `r21eed4b9a2`,
`r4b819f5f5c`, `r63753be522`, `r9912097e71`, `re396c773d1`, `recf9af6634`
— 전부 "OOM 4회 재시도(최소 96px)에도 실패해 포기함"이었다(2-9절에서 예상한
그대로).

**원인 확정**: 로컬 `data/raw/train/records.jsonl`에서 이 7건을 조회해
`page_title` 길이를 재보니 **24,300~43,800자**였다(정상 레코드는 수십 자
수준). 실제 내용을 보면:
```
동구 상수도사업소 > \r\n\t\t\t\r\n\t\t\t\t\r\n\t\t\t\r\n\t\t\t\t\r\n...
```
브레드크럼(`동구 상수도사업소 >`) 뒤에 `\r\n\t...` 패턴이 수백~수천 번
반복되는 **스크레이핑 잔재**다(원본 웹페이지의 들여쓰기 공백이 텍스트로
그대로 딸려 들어온 것으로 보임 — 실제 정보는 없다). `build_user_prompt`
(`src/alteye/consistency/prompts.py`)가 `record.page_title`을 정리 없이
그대로 프롬프트에 넣고 있었다. 이 텍스트가 (공백도 토큰화되므로) 프롬프트
시퀀스 길이를 비정상적으로 늘려, 2-8절에서 본 bitsandbytes의 "inner
dimension이 정렬 안 됨 → 느린 폴백 커널" 경로를 타게 만들고, 그 폴백
경로가 메모리를 훨씬 더 써서 **이미지 크기와 무관하게**(96px까지 줄여도)
OOM이 났던 것이다. 2-9절의 "텍스트 시퀀스 쪽으로 추정"이 맞았다.

**조치** (`src/alteye/consistency/prompts.py`): `_clean_free_text()`를
추가해 `page_title`/`link_dest`를 프롬프트에 넣기 전 공백을 한 칸으로
정리(`\s+` → `" "`)하고 200자로 자른다. `alt_text`는 이미
`preprocessing.text.normalize_alt_text`로 로더 단계에서 정리되지만,
`page_title`/`link_dest`는 원본 그대로 스키마를 통과하므로(`context_text`만
`Field(max_length=500)`으로 막혀 있고 이 둘은 길이 제한이 없었다) 여기서
막았다. 데이터 자체(`records.jsonl`/`.csv`)나 스키마는 건드리지 않았다 —
다른 곳에서 `page_title` 원본이 필요할 수도 있어, 문제가 실제로 발생하는
지점(VLM 프롬프트 조립)에서만 정리한다.

**로컬 검증(GPU 없음)**: `tests/test_prompts.py` 추가(3건) — 정상
`page_title`은 그대로 통과하는지, 위 실제 패턴과 같은 형태(브레드크럼 +
`\r\n\t` 3000회 반복)의 `page_title`이 프롬프트에서 200자 이내로 줄고
탭/개행이 안 남는지, `link_dest`도 같은 방식으로 정리되는지 확인했다.
`pytest` 26건 전부 통과. **다음 Kaggle 실행에서 확인할 것**: 이 7건이
포함된 3-2절(또는 4절)을 재실행해 `.failures.jsonl`이 비는지, 즉 이
조치로 이 레코드들이 실제로 성공 처리되는지 검증한다.

## 2-11. exp_00 Qwen2.5-VL-7B 제로샷 520건 결과 + 두 가지 후속 문제 (2026-10-07)

**Qwen 결과** (519/520건 채점, `--load-in-4bit`, 긴 변 768px, 문맥 포함):
binary F1 **0.479**, macro F1(7class) **0.091**, weighted score 0.285. 라벨별 F1은 적절 0.306,
불충분형 0.264, 무의미형 0.068, 나머지(파일명형·중복형·장식오용형·무관형) 0.0. 대회 베이스라인
(0.687 / 0.513)보다 낮다. 지표 표와 분석은 [06_results_comparison.md](06_results_comparison.md).
실패는 1건(`r36f5a82429`)뿐이었다(아래 1번).

**1. 누락 1건 `r36f5a82429` — alt_text가 6,119자.** 이 레코드는 `page_title`이 18자로 정상이다.
`alt_text`에 페이지 본문 전체가 들어 있어(정답 "적절") 프롬프트 시퀀스가 폭증했다. 2-10절의 `page_title`
문제와 같은 유형이지만 필드가 다르다(`alt_text`에는 `page_title`과 달리 길이 제한이 없었다).
조치: `prompts.py`의 `_truncate_alt()`로 프롬프트에 넣는 alt를 500자로 자르고 `… (총 N자, 이하 생략)`을
붙인다. 공백 정리는 하지 않는다(alt는 내용 자체가 판정 대상이고 이미 `normalize_alt_text`를 거친다).
규칙 기반 힌트(`has_filename_pattern` 등)는 자르기 전 원문으로 계산한다. 이 변경은 500자 초과 alt에만
영향을 주므로 이미 기록된 519건은 다시 돌릴 필요가 없다. 노트북 4-1절이 이 한 건만 실행한다.

**2. VARCO-VISION-2.0-1.7B 출력이 전부 깨진 텍스트.** 520건 실행 로그에서 `lm_head.weight | MISSING
(newly initialized because missing from the checkpoint)`가 떴고, 출력은 태국어/중국어/`_else` 반복 같은
쓰레기였다(JSON 파싱 전부 실패 → "불충분형" 폴백이라 예측도 전부 무의미). HF `config.json`을 확인하니
최상위 `tie_word_embeddings=False`, `text_config.tie_word_embeddings=True`(백본 Qwen3)이고 체크포인트에는
`lm_head`가 없다. 그래서 `lm_head`가 랜덤 초기화됐다. 조치: `hf_backend.py`의
`tie_lm_head_if_text_backbone_ties()`가 "text_config는 공유인데 최상위는 아닌" 경우에만
`lm_head.weight = 임베딩.weight`로 연결한다. **조건부인 이유**: Qwen2.5-VL-7B는 `text_config`가 공유가
아니고 `lm_head`가 체크포인트에 있어, 무조건 연결하면 정상 가중치를 덮어써 망가진다. 이전 VARCO
예측은 전부 폐기했다. **이 수정은 GPU 없이는 end-to-end 검증이 불가능**하다(가짜 모델 단위 테스트
3건만 가능). 그래서 노트북 4-2절에서 10건 스모크(`[tie]` 로그, 정상 JSON, 라벨 다양성)를 통과한 뒤에만
520건(4-3절)으로 간다. Kaggle의 transformers 버전이 로컬(4.57.6)과 달라 로컬에서 재현이 안 되므로
Kaggle 로그의 `[tie]` 메시지가 결정적 확인이다.

**로컬 검증**: `pytest` 31건 통과(`test_prompts.py` alt 제한 2건, `test_hf_tie.py` 3건 추가).

**Kaggle 재실행 결과 (2026-10-08)**
- **VARCO 스모크 10건 통과**: `[tie] … lm_head를 임베딩에 연결했습니다` 로그 확인, 출력이 정상 텍스트로 돌아왔고
  라벨이 5종으로 나왔으며 최대 VRAM 4.27GiB. 수정이 의도대로 동작했다.
- **Qwen 누락 1건**: alt 500자 제한 후 정상 처리(`r36f5a82429` → 불충분형, 정답은 적절). Qwen 520건 완성.
- **VARCO 520건 완료**(81분, 9.4초/건): binary F1 0.491, macro F1 0.095. 실패 0건. 단 JSON 파싱 폴백이
  86건(17%, Qwen은 5건)이고 예측의 75%가 중복형·장식오용형에 몰렸다. 프롬프트의 라벨 설명 문구를 그대로
  가져다 쓰는 경향이 보인다. 두 모델 모두 이진 F1이 "전부 부적절" 상수 예측기(0.497) 수준이다.
  상세 비교와 해석은 [06_results_comparison.md](06_results_comparison.md).
- **exp_00 상태: 완료**(두 모델 520건). 남은 실험은 exp_01(문맥 ablation, Qwen `--no-context`)과 exp_02.

## 2-12. exp_01 문맥 ablation 결과: 문맥을 빼면 오히려 좋아졌다 (2026-10-08)

**설정**: Qwen2.5-VL-7B, `--load-in-4bit --no-context --reload-every 25`, val 520건. 제거되는 것은
`page_title`과 카테고리(`heading_path[0]`)뿐이고, `in_link`/링크 표시 텍스트/주변 텍스트는 유지된다.
**결과**: 520/520건, 실패 0건, 55.7분.

| 조건 | binary F1 | macro F1 | weighted | 적절 | 불충분형 | 무관형 |
|---|---|---|---|---|---|---|
| 문맥 포함 | 0.478 | 0.091 | 0.285 | 0.305 | 0.263 | 0.0 |
| 문맥 미포함 | 0.492 | 0.117 | 0.305 | 0.396 | 0.300 | 0.045 |

**가설**("문맥을 넣으면 무관형·불충분형 F1이 오른다")은 **반증**됐다. 예측이 달라진 113건 중 문맥 미포함만 맞은
건 49, 문맥 포함만 맞은 건 18이다(부호검정 양측 p≈0.0002). 가장 큰 변화는 "적절" 예측이 98→127로 늘고
무의미형이 198→168로 줄어든 것이다. 이 실험은 개입(프롬프트 토글)이라 "이 프롬프트에서 page_title/카테고리를
빼면 결과가 이렇게 바뀐다"는 인과 주장은 가능하다. 다만 **한계**가 있다: (1) 모델 1개·프롬프트 1종·1회 실행(탐욕
디코딩이라 결정적이지만 표본은 520건), (2) 빠진 문맥이 일부분(page_title+카테고리)이라 "문맥 전반이 해롭다"로
일반화할 수 없다, (3) 개선 폭에도 불구하고 binary F1 0.492는 여전히 "전부 부적절" 상수 예측기(0.497)보다
낮다. 왜 그런지는 확인하지 않았다(추정: page_title/카테고리 문구가 모델을 더 엄격한 판정으로 끌고 감 —
미검증). 후속 가설은 07_error_analysis.md H7.

## 2-13. 8단계 개선 실험 (imp_01~03) 기록 (2026-10-08)

오류 분석(07)의 가설 H1·H2를 실험으로 옮겼다. 실험 ID별 설정·결과는 `experiments/imp_*/`, 가설→시도→결과 서술과
평가 위생 규칙(val은 변형당 1회, 규칙 근거는 train split만)은 [08_improvements.md](08_improvements.md).
imp_01만 Kaggle GPU가 필요하고(노트북 5-1절, `--empty-alt-hint`), imp_02/03은 기존 예측에 후처리를 적용하는 오프라인
실험이다(`scripts/score_predictions.py`, `scripts/rule_stats.py`). 구현: `consistency/postprocess.py`.
핵심 사실: 빈 alt 규칙은 train 604건에서 예외 0건이나 binary F1을 낮추고(0.478→0.456) 테스트에서는 적용 범위가
8%뿐이다. 파일명 확장자 규칙은 val 19건이 한 페이지 클러스터이고 테스트에는 0건이다.

## 2-14. Kaggle 세션이 실행 도중 메시지 없이 종료됨 (2026-10-08)

**증상**: 노트북 5-1절(imp_01, 520건 1시간짜리)을 돌리는 도중 세션이 에러 메시지 없이 3번 종료됐다. "View session
metrics"에도 들어가지지 않아 원인을 확인하지 못했다(세션이 이미 죽은 상태라 접근이 막힌 것으로 추정). 같은 조건의 이전 1시간짜리
실행(exp_00 Qwen, exp_01)은 성공했으므로 코드가 새로 깨진 것인지는 불명이다. **원인은 미확정**이다: 후보는 호스트 RAM 부족(커널
강제 종료), 주당 GPU 할당량 소진, 브라우저 연결 끊김/유휴로 인한 플랫폼 종료다.

**조치 (원인 확정 전 완화책)**
1. `eval_zeroshot.py`에 `[MEM]` 로그를 추가했다(10건마다와 모델 재로드 직후에 `rss`, `ram_avail/total`, `gpu_alloc`,
   `gpu_reserved`). 세션이 죽으면 셀 출력에 남은 **마지막 `[MEM]` 줄**이 단서다(호스트 RAM이 바닥이면 RAM 부족, GPU가 바닥이면
   GPU, 둘 다 여유인데 죽으면 플랫폼 쪽 문제).
2. imp_01의 실행 범위를 줄였다: 옵션이 빈 alt 레코드의 프롬프트만 바꾸므로 520건 대신 빈 alt 147건(약 15분) + 대조군
   30건(약 3분)만 돌리고 나머지는 exp_00 예측을 재사용한다. 한계와 대조군의 목적은 [08_improvements.md](08_improvements.md) 1절.
3. 결과 파일을 셀이 끝날 때마다 바로 다운로드하도록 노트북에 안내했다(세션이 죽으면 `/kaggle/working`이 사라진다).

**추가 증거(같은 날 imp_01 빈 alt 147건 실행)**: 첫 실행은 끝까지 완료됐고 `[MEM]`은 내내 여유로웠다(`rss`=5.2GiB, `ram_avail`=25/31GiB, `gpu_alloc`=5.8GiB, 재로드 직후에도 동일). 즉 **호스트 RAM 부족이나 GPU 메모리 부족은 이 실행 동안은 원인이 아니었다.** 세션은 첫 셀이 끝난 직후 두 번째 셀(대조군)의 초반에 또 종료됐다. 두 번째 프로세스가 모델을 새로 로드하는 순간의 호스트 메모리 순간 최대치, 또는 연속 실행에 따른 플랫폼 쪽 종료가 후보지만 둘 다 미검증이다. 예측 파일도 이때 잃었다. 교훈: 셀이 끝나면 **다음 셀을 실행하기 전에** 결과 파일을 먼저 다운로드한다.

**아직 모르는 것**: 종료가 어느 시점(몇 분 후)에 일어나는지, 마지막 `[MEM]` 값이 무엇인지. 다음 실행에서 이 로그로
원인을 좁힌다. 호스트 RAM이 원인이면 모델 재로드(`--reload-every`)가 호스트 메모리를 회수하지 못하는 누수 가능성이 있고, 그
경우 `--reload-every 0`으로 재로드를 끄는 것이 다음 시도다.

## 2-15. 데이터셋 업데이트(2026-10-07, 가이드라인 v1.0) 대응 (2026-10-08)

**무엇이 바뀌었나** (`CHANGELOG_데이터변경이력.md`, 로컬 데이터와 직접 대조해서 확인): 학습 라벨 **37건**만 바뀌었다
(36건 적절→불충분형, 1건 적절→중복형). 다른 필드, 이미지(2,400장 이름·크기 동일), **테스트 600건과 정답은 변경 없음**,
대회 베이스라인(평가셋 macro 0.513 / 이진 0.687)도 그대로다. 36건은 전부 빈 alt 썸네일이고, v1.0은 "링크 텍스트와 인접 텍스트를
합쳐도 없는 정보가 이미지에만 있으면 불충분형"이라는 판정 절차를 명시했다. 대회 종합 점수 산식은
`0.5×이진 F1 + 0.5×macro F1`(가중치는 사무국 협의로 확정)이고 이진 F1은 "부적절" 탐지, macro는 7개 라벨 F1의 단순 평균이다.

**문제: val이 통째로 바뀐다.** 분할(`group_stratified_split`)이 라벨 분포를 보고 시드를 고르는 "근사 stratify"라서, 새 라벨로
전처리를 다시 돌리면 val 515건 중 **137건만** 기존 val과 겹친다. Kaggle 노트북은 매번 전처리를 다시 돌리므로 새 데이터를 올리면
지금까지의 모든 실험과 비교할 수 없는 다른 val이 된다.

**조치**
1. 기존 val 520개 ID를 `configs/splits/val_ids.json`에 고정했다(record_id만 담겨 대회 데이터 노출 없음).
2. `scripts/preprocess_data.py`가 이 파일이 있으면 라벨 기반 재분할 없이 그대로 쓴다(`--val-ids`, 기본값 이 경로,
   `--recompute-split`으로 끌 수 있음). 목록의 ID가 데이터에 없으면 즉시 실패한다. 테스트: `tests/test_fixed_split.py`.
3. 로컬 `data/raw/train/records.{jsonl,csv}`를 v1.0으로 교체했다(기존은 `records_v0.8labels.*`로 백업, 전처리 산출물도
   `records_processed_v0.8labels.jsonl`로 백업). 고정 분할로 전처리를 다시 돌려 **val ID가 기존과 동일**하고 바뀐 필드는
   라벨 37건뿐임을 확인했다. 새 md5: train `records.csv` `72a8ea68…`, `records_processed.jsonl` `ca8d9e9c…`
   (노트북 1-1/1-2절의 기대 md5를 갱신). test `records.csv`와 `sample_submission.csv`는 기존 md5와 같다.
4. **Kaggle Dataset(`alteye-data`)의 train `records.csv`도 새 버전으로 교체해야 한다**(사용자 작업). 교체하지 않아도
   고정 val ID 덕에 val 구성은 같지만, 노트북이 정답으로 쓰는 라벨이 v0.8로 남고 1-1절 md5가 불일치로 표시된다.

**재채점 (예측은 그대로, 정답만 v1.0)**: val 520건. 상수 예측기 0.497→**0.508**, Qwen 문맥 포함 binary 0.478→0.491(macro
0.091 불변), Qwen 문맥 제외 0.492→0.505(macro 0.117), VARCO 0.491→0.502(macro 0.095→0.098). 바뀐 val 라벨 5건 중 4건이
빈 alt의 적절→불충분형이라 이진 F1이 같이 올랐다. 결론("제로샷은 상수 예측기 수준", "문맥을 빼면 오히려 좋아짐")은 그대로다
(exp_01 부호검정은 v1.0에서도 49 vs 18, p=0.00019로 그대로). imp_02의 비용은 binary -0.022→-0.035로 커졌다(빈 alt 중 불충분형이 늘어서).
전체 표는 [06_results_comparison.md](06_results_comparison.md), imp_02/03은 [08_improvements.md](08_improvements.md).

**시스템 프롬프트는 아직 v0.8 기준이다 (미결정)**: `configs/prompts/system_instructions.md`는 가이드라인 v0.8을 압축한 것이라
**지금까지 모든 실험(exp_00/01, imp_01)이 v0.8 프롬프트로 돌았다.** v1.0은 빈 alt 썸네일 판정 절차(포스터 vs 현장 사진 구분,
인접 텍스트까지 합쳐 판정)와 "링크 밖 이미지의 alt가 캡션과 같으면 중복형" 규칙을 추가했다. 프롬프트를 v1.0으로 갱신하면 모든
레코드의 입력이 바뀌어 520건 재실행이 필요한 새 실험(imp_04 후보)이다. 공식 가이드라인 문구를 쓰므로 데이터 통계에서 규칙을
뽑는 것보다 누수 위험이 적다. 실행은 Kaggle 세션 안정성과 함께 결정한다.

**예측 파일 소실 → 복구와 정리**: 같은 날 오후 `predictions_*.jsonl`이 다운로드 폴더에서 일시적으로 사라졌다가 휴지통에서
복구했다. 복구한 파일로 v1.0 라벨 기준 세부 집계(오류 유형별 건수, 라벨별 F1)를 모두 다시 계산해 06/07 문서에 반영했다
(Qwen 적절→불충분형 144건, 적절→무의미형 125건 등). 대회 관련 파일은 `D:lteye`로 옮겼다: 데이터 압축은
`data/raw/archive/`, 예측 8개는 `experiments/predictions/`(둘 다 `.gitignore`가 막는 경로라 커밋되지 않는다, 파일 설명은
`experiments/predictions/README.md`). 이동은 복사 후 sha256 일치를 확인하고 원본을 지웠다. 단 imp_01(빈 alt 147건)의 예측
파일은 세션 종료로 처음부터 없어 그쪽 수치는 로그 역산값(v0.8 라벨 기준)으로만 남아 있다.

## 2-16. 데이터셋 2차 업데이트(2026-10-13, 가이드라인 v1.1) 대응 (2026-10-27)

**무엇이 바뀌었나** (`CHANGELOG_데이터변경이력.md`, 새 압축 `data_261014.zip`을 로컬 v1.0 데이터와 직접 대조): 라벨 **23건**만 바뀌었다(전부
무관형 → 적절 20건, 불충분형 1건, 무의미형 2건). 학습 이미지 2,400장·테스트 이미지 600장·테스트 레코드(md5)는 모두 변경 없음이다.
대회 측은 평가 데이터 600건 전수와 학습 희소 라벨 112건을 독립 감사해 "무관형은 이미지와 alt가 서로 다른 대상을 가리킬 때만"으로
기준을 엄격히 했다(무관형 학습 38→15건). **평가 데이터 정답 5건도 정정**됐고(최초 배포 이후 처음, 우리는 평가 정답을 갖고 있지
않아 테스트 쪽 변화는 볼 수 없다), 그 결과 **대회 베이스라인 기준선이 평가셋 macro 0.513 → 0.566, 이진 0.687 → 0.689, 종합
0.600 → 0.627로 올랐다**(`베이스라인_20261013.md`). 가이드라인 v1.1의 본문 규칙은 v1.0과 같고 5절에 "판정이 갈리는 경계" 6가지가 추가됐다.

**경계 사례 126건 공개** (`경계사례_20261013.md/.csv`): 사람도 판정이 갈려 라벨을 유지한 구조로, 평가 데이터 109건(600건의 18%)과 학습 17건이다.
대회 측은 "이 구간은 아무리 좋은 모델도 맞히기 어렵다"고 밝혔다. 우리 val과는 5건이 겹치고 **전부 장식오용형**(유형 D, 대회 재판정은 중복형)이다
(07 오류 분석의 H유형 사례 3건 포함).

**우리 val 영향**: 바뀐 val 라벨은 5건(전부 무관형→적절)이고 07 사례 24건의 정답은 그대로다. val 라벨 분포 v1.0→v1.1: 적절 343→348,
무관형 9→4. 고정 val ID 520개는 그대로다.

**조치**
1. 지난번(2-15절)과 같은 절차: 로컬 `data/raw/train/records.{jsonl,csv}`를 v1.1로 교체(기존은 `records_v1.0labels.*`로 백업, 전처리 산출물은
   `records_processed_v1.0labels.jsonl`로 백업). **고정 분할로 전처리를 다시 돌려 val/train ID가 기존과 동일하고 바뀐 필드는 라벨 23건뿐**임을 확인했다.
   새 md5: train `records.csv` `cf0b0467…`, `records_processed.jsonl` `3df77a25…`(Windows CRLF 바이트 기준). **Kaggle 실측(2026-10-27)**: 같은 전처리를 Kaggle에서 돌려 `고정 분할`이 적용되고(val 520건, 라벨 분포가 로컬 v1.1과 동일) md5가 `e54cf2e8…`로 나왔다. 로컬 파일을 CRLF→LF로 정규화하면 정확히 `e54cf2e8…`이라, 차이는 줄바꿈(Windows CRLF / Linux LF)뿐이고 내용은 동일하다. 노트북 1-2절은 LF 정규화 md5(`e54cf2e87e9fcc89baf292afc1fd8501`)로 비교하도록 고쳤다. test `records.csv`와
   `sample_submission.csv`는 기존 md5와 같다.
2. 문서 보관: 새 가이드라인 v1.1, 베이스라인 20261013, 경계 사례 md/csv를 `data/raw/docs/`에 추가, 압축은 `data/raw/archive/data_261014.zip`
   (복사 후 sha256 일치 확인, `D:\`의 원본은 삭제).
3. **모든 예측을 v1.1 라벨로 재채점**(예측 파일 8개 그대로). 결과는 [06_results_comparison.md](06_results_comparison.md):
   상수 예측기 0.497, Qwen 0.481 / 0.091, Qwen 문맥 제외 0.499 / 0.112, VARCO 0.491 / 0.097(binary / macro). 라벨 버전별 변화는 모두 ±0.015 이내이고
   "제로샷은 상수 예측기 수준", "문맥을 빼면 오히려 좋아짐"(부호검정 49 vs 18, p=0.00019)은 그대로다. 달라진 것: **문맥 제외의 무관형 F1 상승(0→0.045)은
   사라졌다**(그 적중이 v1.1이 정정한 라벨이었다). imp_02는 binary -0.038 / macro +0.050 / weighted 0.286→0.292, imp_03은 macro +0.144(한 페이지 19건).
4. 07 오류 분석: 1절 건수를 v1.1로 갱신(적절→불충분형 146, 적절→무의미형 127 등), val 장식오용형 5건이 전부 경계 사례라는 주의를 추가했다.

**Kaggle에서 교체할 파일**: Dataset `alteye-data`의 **`koaltq_train/koaltq_train/records.csv` 하나뿐**이다(새 md5 `cf0b0467b8bca45c77aea9247254916f`).
이미지와 test 파일, sample_submission은 그대로다. 이전 업데이트(v1.0, md5 `72a8ea68…`)를 이미 교체했더라도 다시 교체해야 한다.

**시스템 프롬프트는 여전히 v0.8 기준(미결정, 2-15절과 동일)**: 기준 문서를 v1.0이 아니라 **v1.1 가이드라인**으로 삼아야 한다. 본문 규칙은 v1.0과 같으므로
imp_04(프롬프트 갱신)의 내용은 v1.0 변경점(빈 alt 썸네일 판정 절차, 링크 밖 alt=캡션 → 중복형)에 v1.1의 무관형 기준 강화를 더한 것이다. 특히 무관형은
val 정답 4건에 예측 20건(Qwen)이라 이 기준을 프롬프트에 반영하는 것이 우선순위가 높다.

## 2-17. imp_04 구현: 시스템 프롬프트 v1.1 옵션 (2026-10-27)

2-15/2-16절에서 미뤄둔 "시스템 프롬프트가 v0.8 기준"을 8단계 실험 imp_04로 옮겼다. `load_system_instructions(version=...)`과
`--prompt-version {v0.8,v1.1}`(기본 v0.8)을 추가했고, 새 파일 `configs/prompts/system_instructions_v1.1.md`는 v0.8 프롬프트에 가이드라인 v0.9~v1.1
변경분(빈 alt 썸네일 판정 절차, 링크 밖 alt=캡션 → 중복형, 무관형은 "서로 다른 대상"일 때만)만 더했다. **v0.8 파일은 바꾸지 않았고**
(sha256을 `tests/test_prompt_versions.py`에 고정, Git에 커밋된 버전과 동일) v1.1이 v0.8과 다른 줄은 정확히 4줄임을 테스트로 확인한다. 채택 기준은
결과 전에 `experiments/imp_04_prompt_v11/config.yaml`에 고정했다. Kaggle 실행은 노트북 5-2절(130건씩 4파트, 파트마다 다운로드). 상세는
[08_improvements.md](08_improvements.md) 6절.

**실행 결과 (2026-10-27, 520건, 실패 0건)**: binary 0.474 / macro 0.106 / weighted 0.290(exp_00 0.481 / 0.091 / 0.286). 사전 기준 4개 중 **2개 충족 = 부분 채택**:
(3) 비빈 alt 부작용 없음(적절 적중 69→67)과 (4) weighted 상승 + 정오 변화 유의(36 vs 12, p=0.00072)는 충족, (1) 빈 alt 적절 적중 6건(기준 ≥20)과 (2) 무관형 예측 16건(기준 ≤10)은 미충족. 무의미형 과다 예측은 줄었지만(198→121) 불충분형 과다 예측이 늘었다(204→277). 추론은 +19% 느려졌다(8.1초/건, 70분).

## 2-18. exp_02 QLoRA 구현 (2026-10-27)

**배경**: 제로샷은 프롬프트(imp_01 실패, imp_04 부분 채택)와 후처리(imp_02/03, 테스트 적용 범위 한계)로도 핵심 오류(빈 alt를 적절로 못 냄, 무관형 과다 예측)를 못 풀었다.
사용자가 exp_02(QLoRA)를 승인했다(2026-10-27). 이전 노트북(`02_qlora_finetune.ipynb`)과 설정은 데이터셋 구성, collator, Trainer, 평가가 전부 TODO인 뼈대였다.

**설계 결정(사용자 확정)**
1. **학습 시스템 프롬프트 = 압축 프롬프트**(`ft_compact`, 380토큰: 라벨 7종 한 줄 정의 + 우선순위 + 출력 형식). 실측하니 제로샷 v0.8 프롬프트가 **1,284토큰**(v1.1은 1,770)이라
   학습 시퀀스의 약 70%가 매번 같은 가이드라인 문구였다. 압축하면 시퀀스가 평균 816토큰이라 학습이 2배 이상 빨라진다. 대가: 제로샷과 입력이 달라 "프롬프트 효과"와
   "파인튜닝 효과"가 섞인다(`config.yaml` caveats).
2. **이미지 긴 변 512px**(제로샷은 768px). 이미지 토큰이 평균 191→120개로 줄어든다. 평가도 512px로 한다. 대가: 포스터의 작은 글씨가 뭉개질 수 있다.
3. **벤치마크 먼저**: 5스텝(무작위 40건)으로 step당 시간을, 가장 긴 예제 4개로 최대 VRAM을 잰 뒤 epoch 수(1~3)와 GPU 예산을 정한다.

**구현** (`src/alteye/training/`, `scripts/train_qlora.py`, `notebooks/02_qlora_finetune.ipynb`)
- 학습 입력은 추론과 같은 함수(`build_chat_messages`)로 만들고(테스트로 동일성 확인), 손실은 정답 `{"label": "<라벨>"}<|im_end|>` 10토큰에만 건다. 근거 문장은 데이터에 없어 학습하지 않는다.
- LoRA는 언어 디코더에만 붙인다. **이름 목록(`q_proj`, `gate_proj` 등)으로 지정하면 안 되는 이유를 확인했다**: Qwen2.5-VL의 비전 블록도 `gate_proj/up_proj/down_proj`를 같은 이름으로 쓴다.
  그래서 경로에 `visual`이 들어간 모듈을 제외하는 정규식을 쓰고 테스트로 고정했다(이전 설정 주석의 "비전 인코더 제외"를 실제로 지키는 방법).
- **재개 가능한 학습 루프**: 재개 지점은 옵티마이저 step 하나로 정해지고(섞는 순서가 (seed, epoch)로 결정됨), 체크포인트는 임시 폴더에 쓴 뒤 이름을 바꿔 저장해 저장 도중 종료돼도 반쪽짜리가 안 남는다.
  한 번에 N스텝씩 학습하고 끝나며, 같은 커맨드를 다시 실행하면 이어 간다(세션 종료 2026-10-08 대응).
- 평가는 `eval_zeroshot.py --adapter-path ... --prompt-version ft_compact --max-image-side 512 --max-new-tokens 24`로 기존 채점 파이프라인을 그대로 쓴다.
- **val 누수 방지**: 학습은 train split 1,880건만 쓰고 val 520건은 학습·체크포인트 선택·하이퍼파라미터 선택에 쓰지 않는다. epoch는 시간 예산으로만 정하고 val은 학습 후 한 번만 채점한다.

**설정에서 고친 것(`configs/qlora.yaml`)**: (1) `bnb_4bit_compute_dtype: bfloat16` → **float16**(T4는 bf16 미지원), (2) 데이터 분할 0.8/0.1/0.1(고정 val 520건과 안 맞음) 삭제,
(3) HF Trainer 전용 키(`eval_strategy`, `metric_for_best_model`: val 기반 체크포인트 선택 = 누수)를 삭제하고 `warmup_ratio` 등 실제 쓰는 값으로 교체, (4) `class_weighted_loss` 기본값 true → **false**(exp_02는 가중치 없음, exp_03에서 토글, 미구현 상태에서 true면 학습이 중단됨),
(5) 이전 문서의 소요 시간 추정 "1.5~4시간"은 낙관적이었다. 실측한 시퀀스 길이 기준으로 1 epoch 약 1.6~3.1시간(미실측, 벤치마크로 확정).

**GPU 없이 한 검증** (`tests/test_training_tiny.py` 9건, 작은 랜덤 Qwen2.5-VL + 실제 프로세서, 개발 환경에 `torchvision==0.26.0` 설치): 손실 마스킹, 학습/추론 프롬프트 동일성, LoRA 범위(비전 제외),
역전파가 LoRA에만 흐름, **체크포인트에서 재개한 결과가 끊김 없는 학습과 일치**, 체크포인트 보관 개수와 임시 폴더 정리, 학습률 스케줄, 압축 프롬프트 길이 상한. 전체 1,880건을 학습 형식으로
변환해 시퀀스 길이를 실측했다(평균 816, p95 1,100, 최대 1,609, 2,048 초과 0건).

**한계(중요)**: 학습 코드는 **실제 7B 4bit 모델과 GPU에서 한 번도 실행해 보지 않았다.** 작은 모델로 로직은 검증했지만 bitsandbytes 4bit + gradient checkpointing + fp16 AMP 조합의 메모리·수치 안정성은
Kaggle 벤치마크가 처음 확인한다. 채택 기준(binary ≥ 0.55, macro ≥ 0.30, 빈 alt 적절 ≥ 50, 무관형 예측 ≤ 10)은 결과 전에 `experiments/exp_02_qlora_finetune/config.yaml`에 고정했다.

## 2-19. exp_02 벤치마크 1차 실행 실패: 설정 파일 경로 (2026-10-28)

**관찰**: Kaggle에서 벤치마크 셀을 실행하자 `FileNotFoundError: 'configs/qlora.yaml'`로 시작 직후 종료했다(GPU 측정은 시작도 못 함).
**원인**: `--config`, `--model-config` 기본값이 현재 작업 디렉터리 기준 상대 경로였다. 노트북은 `/kaggle/working`에서 `!python {REPO_DIR}/scripts/train_qlora.py`로 실행하므로 리포 안의 `configs/`를 찾지 못한다. 로컬 테스트는 리포 루트에서 돌려서 못 잡았다.
**조치**: 기본 경로를 스크립트 위치 기준(`REPO_ROOT`)으로 바꾸고 `build_parser()`로 분리, cwd를 바꿔도 기본 경로가 존재하는지 확인하는 `tests/test_train_script_paths.py` 추가. 
**벤치마크 재실행 결과(2026-10-28)**: 샘플당 3.36초, step당 26.8초, 최대 VRAM 9.0/14.6GiB, 1/2/3 epoch = 1.8/3.5/5.3시간. 메모리 여유가 충분하고 시간도 사전 추정 범위 안이다. **epoch는 2로 확정**(470 step, 약 3.5시간): val 성적을 보고 정한 것이 아니라 시간 예산 기준이며, 3 epoch(5.3시간)는 소량 데이터 과적합 위험과 세션 종료 위험 대비 이득이 불확실해 택하지 않았다. 다음: 청크 학습(3절 셀).

## 2-20. exp_02 첫 학습 청크 결과와 세션 소실, 커밋 실행 전환 (2026-10-28)

**관찰**: 첫 60스텝(1청크)은 정상 종료했다(평균 30.5초/step, VRAM 최대 9.1GiB, loss 0.27 -> 0.01~0.2 사이에서 진동, grad norm 0.15~2.0(클리핑 1.0), NaN·발산 없음 -> fp16/GradScaler 학습은 안정). 그러나 다운로드 전에 대화형 세션이 꺼져 `/kaggle/working`의 체크포인트를 잃었다(Output에도 없음). 처음부터 다시 학습해야 한다. 소실된 학습은 약 1시간분이다.
**해석 주의**: loss는 정답 JSON 10토큰 평균이고 라벨 토큰은 1~2개뿐이라, 초반 급락은 출력 형식 학습이다. 판정 학습 여부는 loss로 알 수 없고 val 평가로만 확인한다.
**조치**: 세션이 끊겨도 영향받지 않도록 커밋 실행(Save & Run All)용 `notebooks/02b_qlora_commit_run.ipynb`를 만들었다(`scripts/make_commit_notebook.py`로 02 노트북에서 생성). 학습 470스텝을 한 번에 돌리고(`train_log.txt` 저장), 470스텝 완료를 확인한 뒤에만 val 520건을 평가한다(중간 체크포인트로 평가하면 val 1회 평가 원칙이 깨지므로 셀이 멈춘다). 설정(epoch 2, ft_compact, 512px, val 미사용)은 변경 없음.

## 2-21. exp_02 QLoRA 학습·평가 결과 (2026-10-29)

**ID / 가설**: exp_02_qlora_finetune. QLoRA가 제로샷이 못 푼 오류(빈 alt를 적절로 못 냄, 무관형 과다 예측)를 줄인다.
**설정**: Qwen2.5-VL-7B-Instruct 4bit(nf4, fp16 compute), LoRA r16/alpha32(언어 디코더만), lr 2e-4, 유효 배치 8, 2 epoch(470스텝), ft_compact 프롬프트, 512px, train 1,880건, val 미사용. 커밋 실행(02b 노트북), 평균 25.7초/step. 평가는 checkpoint-470 하나로 val 520건 1회.
**결과**: binary F1 0.752, macro F1 0.556, 빈 alt 적절 적중 103/103, 무관형 예측 1건 -> 사전 등록 기준 4개 모두 충족. 라벨별로는 무의미형 0.933, 파일명형 1.0, 적절 0.886, 불충분형 0.669, 무관형 0.4이고 **중복형, 장식오용형은 0.0**. 상세 표와 혼동행렬은 [results.md](../experiments/exp_02_qlora_finetune/results.md).
**한계**: 입력이 제로샷과 달라(압축 프롬프트, 512px) 파인튜닝 단독 효과는 분리하지 못했다. 중복형 10건·장식오용형 5건은 표본이 작다. 장식오용형 5건은 전부 대회 경계 사례다. 같은 페이지 클러스터(val 파일명형 19건)가 있어 부호검정은 서술용이다.
**운영 기록**: 첫 대화형 세션은 1청크 후 소실(2-20절)돼 커밋 실행으로 처음부터 다시 돌렸다. 학습 로그에서 NaN·발산은 없었다. 어댑터는 `checkpoints/checkpoint-470`(git 미추적)에 보관. 다운로드 과정에서 `adapter_config.json`이 `.jsonl`로 저장돼 이름을 바로잡았다.

## 2-22. imp_05 중복형 규칙 (기각, 2026-10-29)

**ID / 가설**: imp_05_duplicate_link_rule. exp_02가 val 중복형 10건 중 9건을 불충분형으로 틀렸다(H10). train에서 찾은 구조 규칙(링크 안 + link_dest가 "X X" 반복 + alt == X)으로 후처리하면 중복형 F1이 오른다.
**설정**: 모델은 exp_02 그대로, `dup_link_text` 규칙을 후처리로 적용. 사전 기준 4개를 val 적용 전에 `experiments/imp_05_duplicate_link_rule/config.yaml`에 고정. train 통계는 정밀도 98%(96/98), 재현율 71%.
**결과**: val 520건에서 규칙이 **0건 발동**, 모든 점수 불변. 기준 (1)(2)(3) 미충족 -> 기각.
**원인**: train 발동 98건이 고유 page 2개(서구청, 중구청)에서 나온 것이었다. train 중복형 136건도 고유 page는 12개다. 정밀도가 높아 보인 것은 페이지 템플릿 때문이었고 val(다른 도메인)에서는 구조가 달랐다. 상세: [results.md](../experiments/imp_05_duplicate_link_rule/results.md).
**후속**: 규칙 통계는 고유 page 수와 함께 본다(`scripts/rule_stats.py` 보강). exp_03(클래스 가중 손실)은 중복형이 "건수는 많지만 페이지 다양성이 없다"는 점 때문에 효과가 제한적일 수 있다.

## 2-23. exp_03 클래스 가중 손실 (완료, 채택, 2026-10-29)

**ID / 가설**: exp_03_class_imbalance. exp_02가 못 맞힌 중복형·장식오용형이 소수 클래스의 손실 기여 부족 때문이라면 클래스 가중 손실로 F1이 오른다. 원인이 페이지 다양성 부족(imp_05에서 확인)이라면 가중치를 줘도 개선이 없을 것이다. 실험은 두 설명을 가르는 용도다.
**설정**: exp_02와 모든 설정 동일(seed 42 포함), `configs/qlora_exp03.yaml`에서 `class_weighted_loss`만 true. 샘플별 가중치 = 역빈도의 제곱근을 평균 1로 정규화, 상한 5.0(적절 0.64, 불충분형 1.09, 중복형 1.95, 장식오용형 4.97, 무의미형·무관형·파일명형 5.0). 완전 역빈도는 7건 클래스가 180배 무거워져 쓰지 않았다. 대조군은 재실행 없이 exp_02 결과를 쓴다.
**사전 등록 기준**(val 520건, 평가 1회): macro F1 >= 0.586, 중복형+장식오용형 적중 합 >= 3, binary F1 >= 0.722, 적절 F1 >= 0.836. 모두 충족하면 채택. `experiments/exp_03_class_imbalance/config.yaml`.
**구현**: `src/alteye/training/weights.py`, `run_training(sample_weights=...)`, 테스트 2건(가중치 정규화·순서·상한, 가중치 0이면 LoRA 불변). 노트북 `notebooks/03_class_weight_commit_run.ipynb`.
**한계**: 단일 seed라 학습 무작위성 분산을 모른다. 표본이 작아 한두 건이 결과를 좌우한다. 
**결과**(커밋 실행, 470스텝, 평균 27.8초/스텝, val 520건 1회): binary F1 0.765, macro F1 0.618, 적절 F1 0.896, 중복형 F1 0.571(4/10 적중, 예측 4건 전부 정답), 장식오용형 0/5. **사전 기준 4개 모두 충족 -> 채택.** 대가: 무의미형 F1 0.933 -> 0.483(적절 정답 13건 중 12건이 국가기록원 한 페이지의 "원문자료N"인 거짓 양성). 예측이 달라진 52건 중 고침 24/망침 14, 부호검정 p=0.143으로 단일 seed 분산과 구분되지 않는다. 상세: `experiments/exp_03_class_imbalance/results.md`, 06 문서, 07 문서 10절.

## 3. Kaggle 실행 전 보고할 것 (노트북 2절/3절)

`notebooks/01_zeroshot_baseline.ipynb`는 로컬 CPU 실측치(353.6초/건)를
GPU 배속 추정(10~20배, 실측 아님)으로 환산해 미리 적어 뒀다:

| 가정 배속 | Qwen2.5-VL-7B 건당 | 520건 총 시간 |
|---|---|---|
| 10배(보수적) | 35.4초 | 약 5.1시간 |
| 20배(낙관적) | 17.7초 | 약 2.6시간 |

노트북 3절에서 실제로 10건을 먼저 돌려 이 추정을 실측으로 교체한 뒤,
4절(전체 520건)을 실행하기 전에 실측 기반 예상 시간을 다시 보고한다.
VARCO-VISION-2.0-1.7B는 파라미터가 1/4 수준이라 대략 그 절반 이하로
예상하지만 이 역시 실측 전까지는 추정치다.

## 4. Kaggle GPU 할당량 계획 (주당 30시간, 세션당 최대 9~12시간)

두 실험의 예상 소요 시간을 합치면(exp_00 약 2.6~5.1시간 + exp_02 약
1.5~4시간) 세션 하나(9~12시간)에 이론적으로는 다 들어가지만, 다음
이유로 **별도 세션으로 나누는 쪽을 권장**한다:

- exp_00(제로샷)은 exp_02(파인튜닝)의 **비교 기준선**이다. exp_02
  결과를 exp_00과 비교하려면 exp_00이 먼저 끝나 있어야 하므로 순서상
  자연히 분리된다 — 같은 세션에 우겨넣어 병렬로 돌릴 이유가 없다.
- 두 실험을 한 세션에 연달아 넣으면, 앞쪽(exp_00)이 추정보다 길어질
  경우(실측 전까지는 2.6~5.1시간 구간 자체가 넓다) 뒤쪽(exp_02)이
  세션 제한에 밀려 중간에 끊길 위험이 커진다. 분리하면 각 실험이
  자기 세션의 제한 시간을 온전히 쓸 수 있다.
- **권장 순서**: 1) exp_00(제로샷, Qwen2.5-VL-7B + VARCO-VISION-2.0-1.7B)
  세션 → 결과 확인 → 2) exp_02(QLoRA) 세션 → 3) 필요 시 exp_01(문맥
  ablation, exp_00과 같은 노트북 5절)과 exp_03(클래스 불균형, exp_02
  결과 나온 뒤)을 각각 별도 세션으로. 총 4세션 내외, 세션당 실제 사용
  시간 합계는 30시간 할당량 안에 넉넉히 들어올 것으로 추정(위 추정치
  합 약 10~15시간 + exp_01/exp_03 재실행분).
- 세션 하나가 끝날 때마다 반드시 **Save Version(Commit)**을 해야
  `/kaggle/working/`의 결과가 남는다(6절 참고) — 이걸 잊으면 세션
  종료 시 산출물이 날아간다.

## 5. 다음 업데이트에서 채울 것

- Kaggle 10건 실측 → 전체 520건 예상 시간 재확인 → 사용자 보고 → 전체
  실행 → 결과표(binary F1/macro F1/라벨별 F1) `results.md`에 기록
- exp_01(문맥 ablation, 같은 노트북 5절), exp_02(QLoRA, 사용자 승인
  필요), exp_03(클래스 불균형) 순서대로 동일한 방식으로 진행

## 2-24. imp_08 "번호 접두 + 설명은 파일명형이 아니다" 후처리 (2026-10-30)

**ID / 가설**: imp_08_numbered_prefix_rule. test 파일명형 예측 29건이 한 페이지에서 나왔고 21건이 가이드라인 v1.1이 파일명형이 아니라고 명시한 `N페이지_설명 사진` 형태다(07 문서 12절). 모델이 학습에 없던 템플릿을 밑줄 패턴으로 외삽한다는 가설(H17).
**설정**: exp_03 예측 위에 후처리 규칙 `numbered_prefix`(파일명형 예측 + `^\d+페이지_` + 편집 접미사 없음 -> 적절). 사전 기준 3개를 적용 전에 고정.
**결과**: val 발동 0건(점수 불변). test 21건 변경. 리더보드는 결과 대기. 상세는 `experiments/imp_08_numbered_prefix_rule/`.
**한계**: test 예측을 본 뒤 만든 규칙(가이드라인 근거), 대체 라벨이 적절인 것은 가정, 21건이 한 페이지.

## 2-25. imp_09 가이드라인 근거 규칙 추가 탐색 (규칙 없음, 2026-10-30)

**ID / 가설**: imp_09_guideline_rule_scan. imp_08처럼 가이드라인 명시 규칙을 모델이 어기는 사례가 더 있는가.
**설정**: 라벨 데이터(학습+val 2,400건)와 exp_03+imp_08 test 예측을 `scripts/guideline_rule_scan.py`로 점검. 채택 기준(가이드라인 명시, 고유 page 3개 이상, val 부작용 없음)은 `experiments/imp_09_guideline_rule_scan/config.yaml`.
**결과**: 채택 규칙 없음. 기계적 규칙은 모델이 이미 지키거나 해당 사례가 없고, 그룹 다수결은 val 망침 6/고침 0, 역할 표시 alt는 근거 page 1개. 제출 파일 불변. 상세는 08 문서 12절.

## 2-26. exp_04 train+val 전체로 재학습 (완료, 채택, 2026-11-02)

**ID / 가설**: exp_04_full_data. 평가 데이터 macro F1 하락의 원인 중 하나가 학습 데이터의 페이지 다양성 부족(07 문서 11~12절)이라면, 고정 val 520건(소수 클래스 건수와 새 페이지 포함)을 학습에 합쳐 라벨이 있는 2,400건 전체로 학습했을 때 평가 데이터 점수가 오른다.
**설정**: exp_03과 같은 설정에서 `data.train_splits`만 `[train, val]`(`configs/qlora_exp04.yaml`). 스텝 470 -> 600, 클래스 가중치는 2,400건 분포로 재계산. val이 학습에 들어가므로 이 모델은 val로 평가할 수 없다.
**사전 등록**(`experiments/exp_04_full_data/config.yaml`): sanity gate 4개(마지막 25스텝 loss, test 예측 분포, 현재 최고 제출과 일치율, 예측 실패/CSV 검증)와 채택 기준(리더보드 종합 > 0.6134, 아니면 exp_03 + imp_08 유지).
**비용**: Kaggle T4 약 5.5시간.
**한계**: val 검증 불가, 단일 seed, 데이터 증가 효과와 학습 무작위성을 구분할 수 없다.
**결과(리더보드 전)**: 600스텝 학습과 test 600건 추론이 끝났고 sanity gate 4개를 모두 통과했다: 마지막 25스텝 loss 0.0253, 예측 분포 적절 69.8%/불충분형 23.8%/7개 라벨 모두 예측, exp_03 + imp_08과 일치율 88.8%, 실패 0건. 바뀐 67건에서 장식오용형 +16, 중복형 +7 예측이 늘었다. **리더보드: 이진 0.7500 / macro 0.4987 / 종합 0.6243(19팀 중 18위)**. exp_03 + imp_08(0.6134) 대비 이진 -0.028, macro +0.049, 종합 +0.011로 사전 등록 채택 기준을 충족해 채택. 단일 seed라 우연과 구분되지 않는다. 상세: `experiments/exp_04_full_data/results.md`.

## 2-27. exp_05 seed 앙상블 (완료, 채택, 2026-11-02)

**ID / 가설**: exp_05_seed_ensemble. exp_03 + imp_08, exp_04 + imp_08, exp_05(exp_04와 seed만 다른 재학습) + imp_08의 test 예측을 레코드별 다수결로 합치면 개별 모델의 무작위 오류가 줄어 리더보드 종합이 exp_04 + imp_08(0.6243)보다 오른다. exp_03은 이진 F1이, exp_04는 macro F1이 더 높아 오류의 방향이 다르다는 관찰이 근거다.
**설정**: 구성원 exp_05는 `configs/qlora_exp05.yaml`(exp_04와 `training.seed` 42 -> 7만 다름, 샘플 순서가 바뀜). 투표는 `scripts/ensemble_vote.py`(2표 이상 라벨, 세 모델이 모두 다르면 exp_04 라벨). 각 구성원에 imp_08이 이미 적용됨.
**사전 등록**(`experiments/exp_05_seed_ensemble/config.yaml`): 구성원 sanity gate 4개, 채택 기준(앙상블 종합 > 0.6243, 아니면 exp_04 + imp_08 유지), 점수를 본 뒤 구성·규칙을 바꾸지 않음, 앙상블 제출은 1회, 구성원 단독 제출 없음.
**비용**: Kaggle T4 약 5.5시간. **한계**: 같은 설정의 seed 차이라 오류가 상관돼 이득이 작을 수 있고(기대 +0.00~0.02), 평가 600건 1회 제출이라 우연과 구분되지 않으며, exp_04/05는 val을 학습에 썼다.
**결과(리더보드 전)**: 구성원 exp_05 sanity gate 4개 통과(loss 0.0267, 분포 정상, exp_04와 일치율 90.7%, 실패 0). 앙상블 CSV는 exp_04 + imp_08과 26건(4.3%)만 다르다. 만장일치 506, 다수결 91, 동률 3. 오류가 공유돼 이득은 작을 것으로 본다. **리더보드: 이진 0.7836 / macro 0.5368 / 종합 0.6602(23팀 중 19위)**, exp_04 + imp_08(0.6243) 대비 +0.036, 사전 등록 기준 충족으로 채택. 대회 baseline 종합 0.627을 처음 넘었다. 변경이 26건뿐인데 향상폭이 사전 기대(+0.00~0.02)보다 커서 우연과 앙상블 효과를 구분할 수 없다. 상세: `experiments/exp_05_seed_ensemble/results.md`.
