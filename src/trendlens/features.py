from __future__ import annotations

import re
import numpy as np
import pandas as pd


def _text_features(series: pd.Series, prefix: str) -> pd.DataFrame:
    s = series.fillna("").astype(str)
    return pd.DataFrame({
        f"{prefix}_chars": s.str.len(),
        f"{prefix}_words": s.str.split().str.len(),
        f"{prefix}_question": s.str.contains(r"\?", regex=True).astype(int),
        f"{prefix}_exclaim": s.str.contains("!", regex=False).astype(int),
        f"{prefix}_digits": s.apply(lambda x: len(re.findall(r"\d", x))),
    }, index=series.index)


def make_features(df: pd.DataFrame, early_minutes: int = 60, metadata_only: bool = False) -> pd.DataFrame:
    steps = max(1, min(144, int(np.ceil(early_minutes / 20))))
    publish = pd.to_datetime(df["PublishDate"], errors="coerce")
    base = pd.DataFrame(index=df.index)
    base["sentiment_title"] = pd.to_numeric(df.get("SentimentTitle", 0), errors="coerce").fillna(0)
    base["sentiment_headline"] = pd.to_numeric(df.get("SentimentHeadline", 0), errors="coerce").fillna(0)
    base["publish_hour"] = publish.dt.hour.fillna(0)
    base["publish_weekend"] = publish.dt.dayofweek.isin([5, 6]).astype(int)
    base = pd.concat([
        base,
        _text_features(df.get("Title", pd.Series("", index=df.index)), "title"),
        _text_features(df.get("Headline", pd.Series("", index=df.index)), "headline"),
    ], axis=1)

    if not metadata_only:
        cols = [f"TS{i}" for i in range(1, steps + 1)]
        arr = df[cols].to_numpy(dtype=float)
        current = arr[:, -1]
        previous = arr[:, -2] if steps >= 2 else np.zeros(len(df))
        first = arr[:, 0]
        recent = current - previous
        base["early_popularity"] = current
        base["first_interval"] = first
        base["recent_gain"] = recent
        base["mean_gain"] = current / steps
        base["growth_ratio"] = (current + 1) / (previous + 1)
        if steps >= 3:
            gains = np.diff(np.c_[np.zeros(len(df)), arr], axis=1)
            base["gain_std"] = gains.std(axis=1)
            base["last_vs_mean_gain"] = recent / (gains.mean(axis=1) + 1)
        else:
            base["gain_std"] = 0.0
            base["last_vs_mean_gain"] = 0.0

    categories = pd.get_dummies(df[["Platform", "Topic"]].astype(str), prefix=["platform", "topic"], dtype=int)
    return pd.concat([base, categories], axis=1).fillna(0)


def add_viral_label(df: pd.DataFrame, quantile: float = 0.80) -> pd.DataFrame:
    out = df.copy()
    out["final_popularity"] = pd.to_numeric(out["TS144"], errors="coerce").fillna(0)
    thresholds = out.groupby(["Platform", "Topic"])["final_popularity"].transform(lambda s: s.quantile(quantile))
    out["viral"] = (out["final_popularity"] >= thresholds).astype(int)
    return out
