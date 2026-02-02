from __future__ import annotations

from pathlib import Path
import re
import pandas as pd

PLATFORMS = ("Facebook", "GooglePlus", "LinkedIn")


def _clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [str(c).strip() for c in out.columns]
    return out


def load_demo(data_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    data_dir = Path(data_dir)
    news = _clean_columns(pd.read_csv(data_dir / "news_demo.csv"))
    feedback = _clean_columns(pd.read_csv(data_dir / "feedback_demo.csv"))
    news["PublishDate"] = pd.to_datetime(news["PublishDate"])
    return news, feedback


def load_uci(data_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the extracted UCI dataset directory.

    Expected files include News_Final.csv and platform/topic files such as
    Facebook_Economy.csv. The loader intentionally avoids hard-coding every
    topic filename so it remains compatible with the original archive layout.
    """
    data_dir = Path(data_dir)
    candidates = list(data_dir.rglob("News_Final.csv"))
    if not candidates:
        raise FileNotFoundError("News_Final.csv not found under the provided directory")
    news = _clean_columns(pd.read_csv(candidates[0]))
    news["PublishDate"] = pd.to_datetime(news["PublishDate"], errors="coerce")

    frames: list[pd.DataFrame] = []
    for csv_path in data_dir.rglob("*.csv"):
        if csv_path.name == "News_Final.csv":
            continue
        match = re.match(r"(Facebook|GooglePlus|LinkedIn)_(.+)\.csv$", csv_path.name)
        if not match:
            continue
        platform, topic = match.groups()
        df = _clean_columns(pd.read_csv(csv_path))
        if "IDLink" not in df.columns:
            continue
        ts_cols = [c for c in df.columns if re.fullmatch(r"TS\d+", c)]
        if not ts_cols:
            continue
        df = df[["IDLink", *ts_cols]].copy()
        df["Platform"] = platform
        df["Topic"] = topic.lower()
        frames.append(df)
    if not frames:
        raise FileNotFoundError("No platform/topic social-feedback CSV files were found")
    feedback = pd.concat(frames, ignore_index=True)
    return news, feedback


def merged_examples(news: pd.DataFrame, feedback: pd.DataFrame) -> pd.DataFrame:
    keep = [
        "IDLink", "Title", "Headline", "Source", "Topic", "PublishDate",
        "SentimentTitle", "SentimentHeadline"
    ]
    available = [c for c in keep if c in news.columns]
    base = news[available].copy()
    if "Topic" in base.columns:
        base = base.rename(columns={"Topic": "NewsTopic"})
    out = feedback.merge(base, on="IDLink", how="left")
    if "Topic" not in out.columns and "NewsTopic" in out.columns:
        out["Topic"] = out["NewsTopic"]
    if "Topic" in out.columns:
        out["Topic"] = out["Topic"].astype(str).str.lower()
    return out
