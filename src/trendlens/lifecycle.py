from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

TS_COLS = [f"TS{i}" for i in range(1, 145)]


def trajectory_features(df: pd.DataFrame) -> pd.DataFrame:
    values = df[TS_COLS].to_numpy(dtype=float)
    final = np.maximum(values[:, -1], 1.0)
    normalized = values / final[:, None]
    increments = np.diff(np.c_[np.zeros(len(values)), values], axis=1)

    def first_fraction(row: np.ndarray, frac: float) -> int:
        idx = np.flatnonzero(row >= frac)
        return int(idx[0] + 1) if len(idx) else 144

    rows = []
    for i in range(len(df)):
        inc = increments[i]
        norm = normalized[i]
        peak = int(np.argmax(inc) + 1)
        rows.append({
            "share_1h": float(norm[2]),
            "share_3h": float(norm[8]),
            "share_6h": float(norm[17]),
            "share_12h": float(norm[35]),
            "time_to_25": first_fraction(norm, 0.25),
            "time_to_50": first_fraction(norm, 0.50),
            "time_to_75": first_fraction(norm, 0.75),
            "peak_interval": peak,
            "peak_share": float(inc.max() / final[i]),
            "curve_auc": float(np.trapezoid(norm, dx=1 / 144)),
        })
    return pd.DataFrame(rows, index=df.index)


def cluster_lifecycles(df: pd.DataFrame, n_clusters: int = 5, random_state: int = 42):
    feats = trajectory_features(df)
    scaler = StandardScaler()
    x = scaler.fit_transform(feats)
    model = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=20)
    labels = model.fit_predict(x)
    score = float(silhouette_score(x, labels)) if len(set(labels)) > 1 else float("nan")
    return labels, feats, model, scaler, score


def label_clusters(df: pd.DataFrame, labels: np.ndarray) -> dict[int, str]:
    tmp = trajectory_features(df).copy()
    tmp["cluster"] = labels
    centers = tmp.groupby("cluster").mean(numeric_only=True)
    mapping: dict[int, str] = {}
    remaining = set(centers.index.tolist())

    if remaining:
        flash = centers.loc[list(remaining), "share_1h"].idxmax()
        mapping[int(flash)] = "flash"
        remaining.remove(flash)
    if remaining:
        late = centers.loc[list(remaining), "time_to_50"].idxmax()
        mapping[int(late)] = "late_bloom"
        remaining.remove(late)
    if remaining:
        slow = centers.loc[list(remaining), "curve_auc"].idxmin()
        mapping[int(slow)] = "slow_burn"
        remaining.remove(slow)
    for cluster in sorted(remaining):
        mapping[int(cluster)] = "steady" if len(mapping) == 3 else "gradual"
    return mapping
