from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

TOPICS = ["economy", "microsoft", "obama", "palestine"]
PLATFORMS = ["Facebook", "GooglePlus", "LinkedIn"]
LIFECYCLES = ["flash", "steady", "slow_burn", "late_bloom"]


def _curve(kind: str, x: np.ndarray) -> np.ndarray:
    if kind == "flash":
        y = 1 - np.exp(-9 * x)
    elif kind == "steady":
        y = x ** 0.75
    elif kind == "slow_burn":
        y = x ** 1.7
    elif kind == "late_bloom":
        y = 1 / (1 + np.exp(-12 * (x - 0.62)))
        y = (y - y.min()) / (y.max() - y.min())
    else:
        y = x ** 1.1
    return np.clip(y / max(y[-1], 1e-9), 0, 1)


def generate_demo(output_dir: str | Path, n_items_per_topic: int = 200, seed: int = 42) -> tuple[Path, Path]:
    """Generate deterministic UCI-shaped news metadata and social feedback."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    start = pd.Timestamp("2015-11-01 00:00:00")
    rows = []
    feedback_rows = []
    item_id = 100000

    topic_scale = {"economy": 0.95, "microsoft": 1.05, "obama": 1.15, "palestine": 1.0}
    platform_scale = {"Facebook": 1.8, "GooglePlus": 0.65, "LinkedIn": 0.9}
    topic_words = {
        "economy": ["markets", "growth", "jobs", "inflation", "trade"],
        "microsoft": ["software", "windows", "cloud", "devices", "AI"],
        "obama": ["policy", "speech", "election", "congress", "campaign"],
        "palestine": ["talks", "region", "diplomacy", "conflict", "aid"],
    }
    title_templates = [
        "What the latest {word} numbers reveal",
        "Why {word} is suddenly getting attention",
        "Five things to know about {word}",
        "Inside the new debate over {word}",
        "A closer look at {word} this week",
        "Could {word} change faster than expected?",
    ]

    for topic in TOPICS:
        for _ in range(n_items_per_topic):
            item_id += 1
            publish_date = start + pd.Timedelta(minutes=int(rng.integers(0, 8 * 30 * 24 * 60)))
            sentiment_title = float(np.clip(rng.normal(0.05, 0.35), -1, 1))
            sentiment_headline = float(np.clip(sentiment_title + rng.normal(0, 0.2), -1, 1))
            word = rng.choice(topic_words[topic])
            template = rng.choice(title_templates)
            title = template.format(word=word)
            headline = f"{title}. Analysis and reactions continue as the story develops."
            source = rng.choice(["Reuters", "AP", "BBC", "CNN", "Guardian", "Bloomberg"])

            final_by_platform = {}
            for platform in PLATFORMS:
                lifecycle_probs = {
                    "Facebook": [0.34, 0.29, 0.21, 0.16],
                    "GooglePlus": [0.25, 0.31, 0.27, 0.17],
                    "LinkedIn": [0.18, 0.34, 0.31, 0.17],
                }[platform]
                lifecycle = rng.choice(LIFECYCLES, p=lifecycle_probs)
                hour_bonus = 1.15 if 7 <= publish_date.hour <= 11 or 17 <= publish_date.hour <= 21 else 0.9
                title_bonus = 1.18 if "?" in title or title.startswith("Five") else 1.0
                sentiment_bonus = 1 + 0.22 * abs(sentiment_title)
                quality = rng.lognormal(mean=3.45, sigma=1.0)
                final = max(1, int(quality * topic_scale[topic] * platform_scale[platform] * hour_bonus * title_bonus * sentiment_bonus))
                final_by_platform[platform] = final

                x = np.linspace(1 / 144, 1, 144)
                base = _curve(lifecycle, x)
                increments = np.diff(np.r_[0, base]) * final
                noise = rng.normal(0, np.maximum(0.3, np.sqrt(np.maximum(increments, 0.1)) * 0.22))
                increments = np.clip(increments + noise, 0, None)
                if increments.sum() == 0:
                    increments[-1] = final
                increments *= final / increments.sum()
                cumulative = np.maximum.accumulate(np.rint(np.cumsum(increments)).astype(int))
                cumulative[-1] = final
                row = {"IDLink": item_id, "Platform": platform, "Topic": topic, "TrueLifecycle": lifecycle}
                row.update({f"TS{i+1}": int(v) for i, v in enumerate(cumulative)})
                feedback_rows.append(row)

            rows.append({
                "IDLink": item_id,
                "Title": title,
                "Headline": headline,
                "Source": source,
                "Topic": topic,
                "PublishDate": publish_date.isoformat(),
                "SentimentTitle": round(sentiment_title, 6),
                "SentimentHeadline": round(sentiment_headline, 6),
                "Facebook": final_by_platform["Facebook"],
                "GooglePlus": final_by_platform["GooglePlus"],
                "LinkedIn": final_by_platform["LinkedIn"],
            })

    news = pd.DataFrame(rows).sort_values(["PublishDate", "IDLink"]).reset_index(drop=True)
    feedback = pd.DataFrame(feedback_rows).sort_values(["IDLink", "Platform"]).reset_index(drop=True)
    news_path = output_dir / "news_demo.csv"
    feedback_path = output_dir / "feedback_demo.csv"
    news.to_csv(news_path, index=False)
    feedback.to_csv(feedback_path, index=False)
    return news_path, feedback_path
