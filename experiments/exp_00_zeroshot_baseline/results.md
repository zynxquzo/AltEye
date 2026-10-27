# exp_00_zeroshot_baseline — 결과

설정: [config.yaml](config.yaml)

## 파이프라인 검증 완료 (로컬 CPU 스모크 테스트, 2026-09-20)

로컬(CPU-only, `torch.cuda.is_available() == False`) 환경에서
`qwen2.5vl:7b`(Ollama)로 val 레코드 1건을 전체 파이프라인(이미지 로드 →
프롬프트 조립 → 모델 호출 → JSON 파싱 → 정답과 채점)으로 끝까지 돌려
정상 동작을 확인했다.

| 항목 | 값 |
|---|---|
| 레코드 | `r675cde5c1e` (대덕구청 재정·세무포털, alt="예산·재정") |
| 예측 라벨 | 적절 |
| 정답 라벨 | 적절 (일치) |
| 소요 시간 | 353.6초 (모델 로드 4.7초는 별도 워밍업 호출에서 이미 완료된 상태, 순수 추론 시간) |
| 커맨드 | `python scripts/eval_zeroshot.py --backend ollama --model qwen2.5vl:7b --metadata data/processed/train/val_smoke1.jsonl --processed-images-dir data/processed/train/images --raw-images-dir data/raw/train/images --output ...` |

**결론**: 프롬프트 조립(`build_user_prompt`), Ollama 백엔드(`OllamaVLMJudge`),
JSON 응답 파싱(`parse_judge_response`), 채점(`competition_score`)까지
end-to-end로 정확한 라벨을 냈다 — 코드 경로 자체는 정상. 다만 1건에
353.6초가 걸려 520건 전체를 로컬 CPU로 실행하면 약 51시간(353.6×520/3600)이
걸리는 것으로 추산되어 비현실적이다.

**결정(2026-09-20, 사용자 확인)**: 로컬 실행은 이 스모크 테스트로 마무리
하고, 전체 520건 정량 평가는 exp_02(QLoRA)와 동일하게 **Kaggle Notebook**
GPU(`notebooks/01_zeroshot_baseline.ipynb`)로 이관한다(2026-09-20,
Colab 대신 Kaggle로 확정). 노트북은 같은 백엔드 인터페이스
(`HFVLMJudge`, GPU + 4bit 양자화)를 재사용하며, 실행 전 리소스/시간
추정치를 노트북 2절에 기록했고 사용자에게 보고한다.

## Kaggle 1차 실행 중단: CUDA OOM (2026-09-26)

전체 520건 실행에서 1번째(54×54)는 5.2초에 성공했다. 2번째 `r00737652af`(3000×2000, 6.0MP)에서
`CUDA out of memory (Tried to allocate 9.02 GiB)`가 났다(T4 14.56GiB). 원인은 이미지 해상도로 확인했다.
그래서 입력 긴 변 768px 상한, 레코드별 VRAM 정리, OOM 1회 재시도, 재개(resume)를 추가했다.
상세: [docs/05_experiments.md](../../docs/05_experiments.md) 2-5절. 확인할 것: 노트북 3-1절에서 해상도
상위 10건 스모크를 돌려 10/10 통과, `[OOM]` 0건, `[VRAM]` 최대치를 여기에 기록한다.

| 확인 항목 | 결과 |
|---|---|
| 해상도 상위 10건 예측 수 | (Kaggle 실행 대기) |
| `[OOM]` 재시도 발생 | (Kaggle 실행 대기) |
| 최대 VRAM 할당량 | (Kaggle 실행 대기) |
| 초/건 (평균) | (Kaggle 실행 대기) |

## Kaggle 2차 실행 중단: 53번째 레코드 OOM + val 52건 전부 "무의미형" (2026-09-26)

2-5절 조치를 반영한 뒤 4절을 다시 돌렸으나 53번째 레코드(`r00d1033681`)에서
384px 재시도까지 실패하며 OOM이 났고, 그 전 52건이 전부 "무의미형"으로
나왔다(학습셋 실제 분포상 1% 미만인 소수 클래스라 비정상). 조사 결과
`parse_judge_response`의 JSON 추출이 "첫 `{`~마지막 `}`" 그리디 매칭이라, 모델이
시스템 프롬프트의 출력 형식 예시를 답변과 함께 반복하면 실제 답변 JSON을 못 찾고
텍스트 스캔 폴백(라벨 우선순위 스캔)으로 넘어가 같은 라벨에 수렴할 수 있는 버그를
찾아 고쳤다. 다만 이것이 유일한 원인인지는 미확정 — 원본 모델 응답을 본 적이 없어서
`--raw-response-log`/`--debug-image-dir`를 추가했다. 메모리 쪽은 코드 리뷰상
누수 경로를 찾지 못했지만, CUDA 예약 메모리 파편화 가능성에 대비해
`--reload-every`(N건마다 모델 재로드)를 추가했다. 상세: [docs/05_experiments.md](../../docs/05_experiments.md)
2-6절. **다음 확인할 것**: 노트북 3-2절(60건 진단, `r00d1033681` 포함)에서 라벨
분포가 정상적으로 나오는지, `[VRAM]` 최대치가 안정적인지. 통과하면 기존
`predictions_qwen25vl.jsonl`의 (파싱 버그 영향을 받았을 수 있는) 52건을 지우고
4절을 재개한다.

## 3-1절 OOM 원인 확정: 메모리 누적 아님, 레코드별 bitsandbytes 폴백 (2026-09-26)

`--reload-every 1`(매 레코드 직전 모델 완전 재로드)로 재실행해도 같은 레코드
(`r36f5a82429`)가 384px까지 줄여도 여전히 OOM이었다 — 레코드 간 누적이 아니라
이 레코드 하나의 문제로 확정됐다. 로그에 `inner dimension (3420) is not aligned
for fast kernel with blocksize=64, falling back to slower implementation`
경고가 같이 떠서, bitsandbytes 4bit 커널이 이 레코드의 시퀀스 길이에서 메모리를
훨씬 더 쓰는 느린 폴백 경로로 전환했다는 걸 알 수 있었다. 1회 재시도(768→384)를
`oom_retry_floor`(기본 64px) 밑으로 갈 때까지 계속 절반씩 줄이는 재시도 사다리로
바꿨다. 상세: [docs/05_experiments.md](../../docs/05_experiments.md) 2-7/2-8절.

## 재시도 사다리도 실패 — 레코드 단위 실패 허용으로 전환 (2026-09-27)

`r36f5a82429`가 768→384→192→96px까지 4단계 재시도 전부 실패했다(96px에서도
동일하게 OOM) — 이미지 해상도가 원인이 아니라는 뜻이다. 근본 원인은 아직
못 찾았지만, 이런 레코드가 520건 안에 더 있으면 무인 실행이 불가능하므로
`scripts/eval_zeroshot.py`가 레코드 하나의 실패로 전체가 죽지 않고
`<output>.failures.jsonl`에 기록한 뒤 다음 레코드로 계속 진행하도록 바꿨다.
상세: [docs/05_experiments.md](../../docs/05_experiments.md) 2-9절.

## 근본 원인 확정: `page_title` 스크레이핑 잔재 — 정리 필터 추가 (2026-09-27)

노트북 3-2절(60건 진단) 실행 결과 53/60건 성공(라벨 분포도 다양하게 나와
파싱 버그 수정이 유효함을 확인), 실패 7건 전부 OOM. 이 7건의 `page_title`이
24,300~43,800자였다 — 브레드크럼 뒤에 `\r\n\t...`가 수백~수천 번 반복되는
스크레이핑 잔재(실제 정보 없음)였다. 정리 없이 프롬프트에 그대로 들어가
시퀀스 길이가 폭증했고, 이게 bitsandbytes 느린 폴백 경로(2-8절)를 유발해
이미지 크기와 무관하게 OOM이 났던 것으로 확정됐다. `build_user_prompt`에서
`page_title`/`link_dest`를 공백 정리 + 200자로 자르도록 고쳤다. 상세:
[docs/05_experiments.md](../../docs/05_experiments.md) 2-10절.

## 결과 표 (v1.1 라벨로 재채점, 2026-10-27)

데이터 업데이트 2회(2026-10-07 가이드라인 v1.0: 학습 37건, 2026-10-13 v1.1: 학습 23건 + 평가 5건 정정)를 반영했다. 예측은 그대로이고 정답만 바꿔 다시 채점했다(라벨 버전별 binary: Qwen 0.478 → 0.491 → 0.481, VARCO 0.491 → 0.502 → 0.491, 상수 0.497 → 0.508 → 0.497). val 520개 ID는 고정(`configs/splits/val_ids.json`).

| 모델 | binary F1 | macro F1(7class) | weighted score | 비고 |
|---|---|---|---|---|
| 대회 베이스라인(제로샷 VLM, 참고용) | 0.689 | 0.566 | 0.627 | 평가셋 584건 기준, `data/raw/docs/베이스라인_20261013.md`(2026-10-13 갱신, 이전 0.687 / 0.513) |
| (기준) 전부 "부적절" 예측 | 0.497 | - | - | 상수 예측기 이론값(v1.1 라벨, 정답 부적절 172/520) |
| Qwen2.5-VL-7B-Instruct (제로샷) | **0.481** | **0.091** | 0.286 | 520/520건(2026-10-07 Kaggle, 4bit·768px·문맥 포함). 519건 + `r36f5a82429`(alt 500자 제한 후 별도 실행) 병합 |
| VARCO-VISION-2.0-1.7B (제로샷) | **0.491** | **0.097** | 0.294 | 520/520건. lm_head tie 수정 후 재실행(1차 실행은 폐기). 파싱 폴백 86건 |

두 모델 모두 이진 F1이 상수 예측기(0.497)보다 낮다(제로샷 상태에서 적절/부적절 판별이 사실상 무정보).
분석(예측 분포, 빈 alt 편향, 파일명형 오분류, VARCO의 라벨 문구 의존)은 [docs/06_results_comparison.md](../../docs/06_results_comparison.md),
후속 문제 2건의 원인과 조치는 [docs/05_experiments.md](../../docs/05_experiments.md) 2-11절.

## Kaggle 실행 리소스 추정 (실측 아님 — 로컬 CPU 1건 353.6초를 GPU 배속으로 환산)

| 가정 배속 | Qwen2.5-VL-7B 건당 예상 | 520건 예상 총 시간 |
|---|---|---|
| 10배 (보수적) | 35.4초 | 약 5.1시간 |
| 20배 (낙관적) | 17.7초 | 약 2.6시간 |

VARCO-VISION-2.0-1.7B는 파라미터가 1/4 수준이라 위 추정치의 대략
1/2~1/4로 예상(실측 필요). 노트북 3절에서 10건 먼저 실측한 뒤 4절
전체 실행 여부/예상 시간을 다시 보고한다.
