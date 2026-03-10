from __future__ import annotations

from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .data import merged_examples
from .features import add_viral_label
from .lifecycle import cluster_lifecycles, label_clusters, TS_COLS
from .models import evaluate_models


def _plot_lifecycles(df, out_path: Path):
    fig, ax = plt.subplots(figsize=(9, 5))
    for name, group in df.groupby("lifecycle"):
        vals = group[TS_COLS].to_numpy(dtype=float)
        final = np.maximum(vals[:, -1], 1)
        norm = vals / final[:, None]
        median = np.median(norm, axis=0)
        ax.plot(np.arange(1, 145) * 20 / 60, median, label=name)
    ax.set_xlabel("Hours since publication")
    ax.set_ylabel("Share of final 48h popularity")
    ax.set_title("Discovered popularity lifecycle shapes")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_prediction(results, out_path: Path):
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, group in results.groupby("model"):
        group = group.sort_values("early_minutes")
        ax.plot(group["early_minutes"], group["average_precision"], marker="o", label=name.replace("_", " "))
    ax.set_xlabel("Minutes of engagement observed")
    ax.set_ylabel("Average precision")
    ax.set_title("How quickly can virality be predicted?")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def run_analysis(news: pd.DataFrame, feedback: pd.DataFrame, output_dir: str | Path) -> dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    df = merged_examples(news, feedback)
    df = add_viral_label(df)

    labels, shape_features, _, _, silhouette = cluster_lifecycles(df, n_clusters=4)
    mapping = label_clusters(df, labels)
    df["cluster"] = labels
    df["lifecycle"] = pd.Series(labels, index=df.index).map(mapping)

    model_results, predictions, cutoff = evaluate_models(df)
    best = model_results.sort_values("average_precision", ascending=False).iloc[0]

    lifecycle_summary = (
        df.groupby("lifecycle")
        .agg(items=("IDLink", "size"), median_final_popularity=("final_popularity", "median"), viral_rate=("viral", "mean"))
        .reset_index()
        .sort_values("items", ascending=False)
    )
    segment_summary = (
        df.groupby(["Platform", "Topic"])
        .agg(items=("IDLink", "size"), median_final_popularity=("final_popularity", "median"), viral_rate=("viral", "mean"))
        .reset_index()
    )

    model_results.to_csv(output_dir / "model_comparison.csv", index=False, float_format="%.6f")
    lifecycle_summary.to_csv(output_dir / "lifecycle_summary.csv", index=False, float_format="%.6f")
    segment_summary.to_csv(output_dir / "segment_summary.csv", index=False, float_format="%.6f")
    predictions.sort_values("predicted_viral_probability", ascending=False).head(300).to_csv(
        output_dir / "sample_predictions.csv", index=False, float_format="%.6f"
    )
    export_cols = ["IDLink", "Platform", "Topic", "PublishDate", "final_popularity", "viral", "lifecycle"]
    df[export_cols].to_csv(output_dir / "content_lifecycles.csv", index=False)
    _plot_lifecycles(df, output_dir / "lifecycle_shapes.png")
    _plot_prediction(model_results, output_dir / "early_prediction.png")

    summary = {
        "examples": int(len(df)),
        "unique_articles": int(df["IDLink"].nunique()),
        "viral_rate": round(float(df["viral"].mean()), 4),
        "cluster_silhouette": round(silhouette, 4),
        "temporal_cutoff": pd.Timestamp(cutoff).isoformat(),
        "best_model": str(best["model"]),
        "best_window_minutes": int(best["early_minutes"]),
        "best_average_precision": round(float(best["average_precision"]), 4),
        "best_roc_auc": round(float(best["roc_auc"]), 4),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
