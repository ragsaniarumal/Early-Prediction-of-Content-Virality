from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, precision_score, recall_score, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from .features import make_features


@dataclass
class ModelResult:
    name: str
    early_minutes: int
    average_precision: float
    roc_auc: float
    precision: float
    recall: float
    f1: float


def chronological_split(df: pd.DataFrame, train_fraction: float = 0.70):
    dates = pd.to_datetime(df["PublishDate"], errors="coerce")
    cutoff = dates.quantile(train_fraction)
    train = df.loc[dates <= cutoff].copy()
    test = df.loc[dates > cutoff].copy()
    return train, test, cutoff


def _metrics(y_true, probs, threshold=0.5):
    pred = (probs >= threshold).astype(int)
    return {
        "average_precision": float(average_precision_score(y_true, probs)),
        "roc_auc": float(roc_auc_score(y_true, probs)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
    }


def evaluate_models(df: pd.DataFrame, windows=(20, 60, 120), random_state: int = 42):
    train, test, cutoff = chronological_split(df)
    rows = []
    predictions = []

    for minutes in windows:
        variants = [
            ("metadata_logistic", True, Pipeline([
                ("scale", StandardScaler()),
                ("model", LogisticRegression(max_iter=1500, class_weight="balanced", random_state=random_state)),
            ])),
            ("early_logistic", False, Pipeline([
                ("scale", StandardScaler()),
                ("model", LogisticRegression(max_iter=1500, class_weight="balanced", random_state=random_state)),
            ])),
            ("early_random_forest", False, RandomForestClassifier(
                n_estimators=240, min_samples_leaf=6, class_weight="balanced_subsample",
                random_state=random_state, n_jobs=-1
            )),
        ]
        for name, metadata_only, model in variants:
            x_train = make_features(train, minutes, metadata_only=metadata_only)
            x_test = make_features(test, minutes, metadata_only=metadata_only)
            x_test = x_test.reindex(columns=x_train.columns, fill_value=0)
            model.fit(x_train, train["viral"])
            probs = model.predict_proba(x_test)[:, 1]
            metrics = _metrics(test["viral"].to_numpy(), probs)
            rows.append({"model": name, "early_minutes": minutes, **metrics})
            if name == "early_random_forest":
                part = test[["IDLink", "Platform", "Topic", "PublishDate", "final_popularity", "viral"]].copy()
                part["early_minutes"] = minutes
                part["predicted_viral_probability"] = probs
                predictions.append(part)

    results = pd.DataFrame(rows).sort_values(["early_minutes", "average_precision"], ascending=[True, False])
    preds = pd.concat(predictions, ignore_index=True)
    return results, preds, cutoff
