"""page_url 단위 group-stratified train/val 분할.

동일 page_url의 레코드가 train/val에 걸쳐 나뉘면, 같은 페이지의 문맥
(heading_path, context_text, 디자인 패턴)을 모델이 train에서 암기해 val
성능을 부풀리는 누출(leakage)이 생길 수 있다. 그래서 page_url을 그룹으로
묶어 페이지 전체가 한쪽에만 들어가게 한다.

sklearn에는 "그룹 보존 + 라벨 stratify"를 동시에 만족하는 단일 API가 없다
(StratifiedGroupKFold는 val_size를 임의 비율로 못 잡고, GroupShuffleSplit은
stratify를 지원하지 않음). 그래서 GroupShuffleSplit으로 여러 시드를 시도한
뒤, 결과 중 라벨 분포가 원본과 가장 가까운(및 최소 클래스가 val에 과소/
과다 쏠리지 않는) 분할을 선택하는 방식을 쓴다 — "근사 stratify"다.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import GroupShuffleSplit


@dataclass
class SplitResult:
    train_idx: list[int]
    val_idx: list[int]
    seed: int
    max_label_ratio_drift: float
    record_val_fraction: float


def group_stratified_split(
    groups: list[str],
    labels: list[str],
    val_size: float = 0.2,
    n_candidates: int = 300,
    base_seed: int = 42,
    record_fraction_tolerance: float = 0.05,
    min_class_band: tuple[float, float] = (0.5, 1.8),
) -> SplitResult:
    """page_url(groups) 단위로 묶되 labels 분포가 원본과 가깝도록 분할.

    GroupShuffleSplit의 test_size는 "그룹(페이지) 수" 기준 비율이지, 레코드
    수 기준이 아니다. 이 데이터는 페이지당 레코드 수 편차가 매우 크므로
    (최대 143건짜리 페이지 1개 포함, 306개 페이지) 그룹 수만 맞추면 실제
    레코드 수 기준 val 비율이 크게 벗어날 수 있다(실측: 조정 전 시도에서
    val이 전체의 34.5%까지 벌어진 사례 있음).

    그래서 n_candidates개 시드를 시도한 뒤, 다음 우선순위로 후보를 고른다:
    1. 레코드 수 기준 val 비율이 `val_size`에서 `record_fraction_tolerance`
       이내인 후보만 남긴다.
    2. 그중 최소 클래스가 val에 기대치(overall_ratio * len(val)) 대비
       `min_class_band` 배수 범위 안에 드는 후보를 우선한다.
    3. 남은 후보 중 라벨별 절대 비율 편차 평균(mean_abs_drift)이 가장 작은
       것을 최종 선택한다.

    1을 만족하는 후보가 하나도 없으면 레코드 비율 편차가 가장 작은 후보로
    폴백한다(그래도 그룹 누출은 없다 — GroupShuffleSplit 자체가 그룹을
    쪼개지 않으므로).
    """
    groups_arr = np.array(groups)
    labels_arr = np.array(labels)
    unique_labels, overall_counts = np.unique(labels_arr, return_counts=True)
    overall_ratio = {lab: c / len(labels_arr) for lab, c in zip(unique_labels, overall_counts)}
    min_class = unique_labels[np.argmin(overall_counts)]

    candidates = []
    for i in range(n_candidates):
        seed = base_seed + i
        splitter = GroupShuffleSplit(n_splits=1, test_size=val_size, random_state=seed)
        train_idx, val_idx = next(splitter.split(np.zeros(len(groups_arr)), labels_arr, groups_arr))

        val_labels = labels_arr[val_idx]
        val_unique, val_counts = np.unique(val_labels, return_counts=True)
        val_ratio = {lab: c / len(val_labels) for lab, c in zip(val_unique, val_counts)}

        mean_abs_drift = float(
            np.mean([abs(val_ratio.get(lab, 0.0) - overall_ratio[lab]) for lab in unique_labels])
        )
        max_abs_drift = max(abs(val_ratio.get(lab, 0.0) - overall_ratio[lab]) for lab in unique_labels)
        record_val_fraction = len(val_idx) / len(groups_arr)

        expected = overall_ratio[min_class] * len(val_labels)
        min_class_n = int(np.sum(val_labels == min_class))
        lo, hi = min_class_band
        min_class_ok = expected > 0 and lo * expected <= min_class_n <= hi * expected

        candidates.append(
            {
                "result": SplitResult(
                    train_idx=train_idx.tolist(),
                    val_idx=val_idx.tolist(),
                    seed=seed,
                    max_label_ratio_drift=max_abs_drift,
                    record_val_fraction=record_val_fraction,
                ),
                "fraction_dev": abs(record_val_fraction - val_size),
                "min_class_ok": min_class_ok,
                "mean_abs_drift": mean_abs_drift,
            }
        )

    in_tolerance = [c for c in candidates if c["fraction_dev"] <= record_fraction_tolerance]
    if in_tolerance:
        in_tolerance.sort(key=lambda c: (not c["min_class_ok"], c["mean_abs_drift"]))
        return in_tolerance[0]["result"]

    candidates.sort(key=lambda c: c["fraction_dev"])
    return candidates[0]["result"]


def verify_no_group_leakage(groups: list[str], train_idx: list[int], val_idx: list[int]) -> bool:
    """train/val 사이에 겹치는 group(page_url)이 없는지 확인."""
    groups_arr = np.array(groups)
    train_groups = set(groups_arr[train_idx].tolist())
    val_groups = set(groups_arr[val_idx].tolist())
    return train_groups.isdisjoint(val_groups)
