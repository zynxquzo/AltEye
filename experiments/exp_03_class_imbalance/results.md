# exp_03_class_imbalance — 결과

설정과 사전 등록 기준: [config.yaml](config.yaml)

## 상태: 구현·로컬 검증 완료, Kaggle 실행 대기 (2026-10-29)

대조군(class_weight_off)은 exp_02 결과를 그대로 쓴다(같은 설정, 같은 seed). 가중 손실 변형만 새로 학습한다(커밋 실행, 약 4시간).

| variant | binary F1 | macro F1 | 적절 F1 | 중복형 F1 | 장식오용형 F1 | 중복형+장식오용형 적중 |
|---|---|---|---|---|---|---|
| class_weight_off (= exp_02) | 0.752 | 0.556 | 0.886 | 0.0 | 0.0 | 0 |
| class_weight_on (power 0.5, cap 5) | (대기) | (대기) | (대기) | (대기) | (대기) | (대기) |
| 채택 기준 | >= 0.722 | >= 0.586 | >= 0.836 | - | - | >= 3 |
