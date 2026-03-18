from pathlib import Path
import pandas as pd
import streamlit as st
import plotly.express as px

ROOT = Path(__file__).resolve().parent
ART = ROOT / "artifacts"

st.set_page_config(page_title="TrendLens", layout="wide")
st.title("TrendLens")
st.caption("Explore how online content gains attention and how early engagement predicts eventual virality.")

summary = pd.read_json(ART / "summary.json", typ="series")
models = pd.read_csv(ART / "model_comparison.csv")
lifecycles = pd.read_csv(ART / "content_lifecycles.csv", parse_dates=["PublishDate"])
segments = pd.read_csv(ART / "segment_summary.csv")
preds = pd.read_csv(ART / "sample_predictions.csv", parse_dates=["PublishDate"])

c1, c2, c3, c4 = st.columns(4)
c1.metric("Article-platform examples", f"{int(summary['examples']):,}")
c2.metric("Articles", f"{int(summary['unique_articles']):,}")
c3.metric("Best AP", f"{float(summary['best_average_precision']):.3f}")
c4.metric("Best early window", f"{int(summary['best_window_minutes'])} min")

st.subheader("How quickly does prediction improve?")
fig = px.line(models, x="early_minutes", y="average_precision", color="model", markers=True,
              labels={"early_minutes": "Minutes observed", "average_precision": "Average precision"})
st.plotly_chart(fig, use_container_width=True)

left, right = st.columns(2)
with left:
    st.subheader("Lifecycle mix")
    counts = lifecycles["lifecycle"].value_counts().rename_axis("lifecycle").reset_index(name="items")
    st.plotly_chart(px.bar(counts, x="lifecycle", y="items"), use_container_width=True)
with right:
    st.subheader("Popularity by platform and topic")
    st.plotly_chart(px.bar(segments, x="Topic", y="median_final_popularity", color="Platform", barmode="group"), use_container_width=True)

st.subheader("High-risk / high-potential predictions")
platform = st.selectbox("Platform", ["All", *sorted(preds["Platform"].unique())])
view = preds if platform == "All" else preds[preds["Platform"] == platform]
st.dataframe(view.sort_values("predicted_viral_probability", ascending=False).head(50), use_container_width=True)

st.info("The committed dashboard uses the deterministic demo dataset. Run scripts/download_uci.py and scripts/run_uci.py to reproduce the analysis on the full UCI dataset.")
