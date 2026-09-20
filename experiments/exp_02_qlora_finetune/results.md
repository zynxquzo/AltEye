# exp_02_qlora_finetune — 결과

설정: [config.yaml](config.yaml), 노트북: [notebooks/02_qlora_finetune.ipynb](../../notebooks/02_qlora_finetune.ipynb)

## 상태: 실행 보류 — 사용자 승인 대기

GPU/VRAM이 필요한 실제 파인튜닝이라 실행 전 예상 소요 시간과 리소스를
보고하고 승인받기로 했다(요청사항 "주의" 항목). 이 리포지토리의 로컬
환경은 CPU 전용(torch.cuda.is_available() == False, 2026-09-20 확인)이라
애초에 여기서는 돌릴 수 없고, Kaggle Notebook 무료 T4에서 사용자가 직접
노트북을 실행해야 한다(README "로컬 실행 가이드" 3절 원칙과 동일).

**리소스 추정치** (실측 아님, config.yaml `resource_estimate` 참고):

| 항목 | 추정치 |
|---|---|
| 유효 배치 크기 | 8 (per_device=1 × grad_accum=8) |
| 3 epoch 총 스텝 수 | 약 705 |
| 예상 소요 시간 | 1.5~4시간 (T4, 실측 전까지 폭넓은 구간) |
| 예상 VRAM | ~10-13GB |
| 디스크 | 베이스 모델 ~16GB(fp16 원본 다운로드) + LoRA 어댑터 수백MB |
| 리스크 | Kaggle 세션 중간 끊김 가능(9~12시간 제한) — step/epoch마다 체크포인트 저장, GPU 할당량(주당 30시간) 안배 필요 |

실행 승인 시 이 문서에 실제 결과(binary F1/macro F1, exp_00 대비 개선폭)를 채운다.
