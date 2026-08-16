# TrendLens - Early Prediction of Content Virality

**Can the first hour of attention tell us whether an online story will go viral — and do all viral stories grow in the same way?**

TrendLens is a data-science project for studying the *shape* of online popularity, not only its final count. It clusters 48-hour engagement trajectories into recurring lifecycle patterns and tests how accurately eventual virality can be predicted after observing only the first 20, 60, or 120 minutes.

The project is built around the UCI **News Popularity in Multiple Social Media Platforms** dataset, which contains roughly 93,000 news items and social-feedback measurements at 144 consecutive 20-minute intervals over two days. The data covers Facebook, Google+, and LinkedIn across four news topics. The dataset is licensed CC BY 4.0.

Dataset: https://archive.ics.uci.edu/dataset/432/news+popularity+in+multiple+social+media+platforms  
DOI: https://doi.org/10.24432/C5H029

## What this project asks

Most popularity models collapse an article into one number: total likes, shares, or comments. TrendLens instead asks three related questions:

1. **What kinds of popularity lifecycles occur?** A story may spike immediately, grow steadily, or take many hours to break out.
2. **How early can virality be predicted?** The same model is evaluated after 20, 60, and 120 minutes of observed engagement.
3. **How much does early behaviour add beyond metadata?** A metadata-only baseline is compared with models that can see the early trajectory.

## Approach

### 1. Define virality relative to context

Popularity scales differ dramatically by platform and topic. A fixed threshold would make Facebook-heavy topics dominate the label, so an item is treated as viral when its final 48-hour popularity lies in the **top 20% within its platform-topic group**.

### 2. Describe the trajectory

Each article-platform pair is represented by 144 cumulative popularity measurements. Shape features include:

- share of final popularity reached after 1, 3, 6, and 12 hours
- time required to reach 25%, 50%, and 75% of final popularity
- interval containing the largest engagement burst
- size of that burst relative to eventual popularity
- area under the normalized growth curve

K-means clustering over standardized trajectory features is used to discover lifecycle groups. The labels such as `flash`, `slow_burn`, and `late_bloom` are assigned from the resulting cluster shapes; they are not provided to the model.

![Lifecycle shapes](artifacts/lifecycle_shapes.png)

### 3. Predict eventual virality early

Three deliberately simple models are compared:

- **Metadata logistic regression** — title/headline length, sentiment, publish time, platform, and topic
- **Early-growth logistic regression** — metadata plus early popularity/growth features
- **Early-growth random forest** — nonlinear model over the same early information

The train/test split is chronological rather than random so later stories are predicted from earlier ones.

![Early prediction](artifacts/early_prediction.png)

## Reproducible local demo

The repository includes a deterministic UCI-shaped demo dataset so the full workflow can be run immediately without downloading external data.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .[dev,dashboard]
make demo
make test
```

The committed demo contains **800 news items / 2,400 article-platform trajectories**. It is useful for checking the pipeline and dashboard, while `make download && make uci` runs the same analysis against the public UCI dataset.

### Demo benchmark

| Information available | Model | Average precision | ROC AUC |
|---|---|---:|---:|
| Metadata only | Logistic regression | 0.187 | 0.474 |
| First 20 min | Random forest | 0.554 | 0.741 |
| First 60 min | Random forest | 0.571 | 0.763 |
| First 120 min | Random forest | **0.595** | **0.775** |

The demo is intentionally noisy: early engagement helps substantially, but two hours of activity still does not make virality perfectly predictable.

The four discovered trajectory clusters have a silhouette score of **0.504** in the committed demo.

## Run on the UCI dataset

```bash
make download
make uci
```

`make download` fetches the original UCI archive into `data/raw/`, which is excluded from version control. `make uci` automatically discovers the platform/topic time-series files, joins them to `News_Final.csv`, and writes the results to `artifacts/uci/`.

## Explore the results

```bash
make dashboard
```

The Streamlit app shows:

- prediction quality as the observation window grows
- distribution of discovered lifecycle patterns
- median popularity by platform and topic
- high-probability viral predictions for manual inspection

The analysis can also be followed interactively in [`notebooks/trendlens_walkthrough.ipynb`](notebooks/trendlens_walkthrough.ipynb).

## Repository layout

```text
trendlens/
├── app.py                         # Streamlit result explorer
├── artifacts/                    # Reproducible demo tables and figures
├── data/
│   ├── demo/                     # Deterministic UCI-shaped demo data
│   └── raw/                      # Downloaded UCI data (git-ignored)
├── notebooks/
│   └── trendlens_walkthrough.ipynb
├── scripts/
│   ├── download_uci.py
│   ├── generate_demo.py
│   ├── run_demo.py
│   └── run_uci.py
├── src/trendlens/
│   ├── analysis.py               # End-to-end analysis
│   ├── data.py                   # Demo/UCI loaders
│   ├── features.py               # Metadata and early-growth features
│   ├── lifecycle.py              # Lifecycle features and clustering
│   ├── models.py                 # Temporal evaluation
│   └── simulate.py               # Deterministic demo generator
└── tests/
```

## Why the time split matters

A random split lets articles published at almost the same time appear in both train and test data. That can make performance look better than a real forecasting setting. TrendLens sorts by publication date and trains only on the earlier 70% of examples.

## Limitations

- Popularity is platform-specific and should not be interpreted as content quality.
- The UCI data covers four topics and a historical 2015–2016 period, so the numerical results should not be generalized to today's social platforms.
- The 144 measurements are cumulative social-feedback counts; they do not reveal individual users or the social graph behind a cascade.
- The models use lightweight text-derived features rather than transformer embeddings so the project remains focused on temporal behaviour.
- The committed demo data is synthetic and exists only for reproducibility; claims about the original dataset should be based on `make uci` outputs.

## Tests

```bash
make test
```

The test suite checks deterministic data generation, context-relative virality labels, feature windows, chronological splitting, lifecycle-feature bounds, clustering, model execution, and UCI-style file loading.

## Data citation

Nuno Moniz and Luís Torgo. *News Popularity in Multiple Social Media Platforms*. UCI Machine Learning Repository, 2018. DOI: 10.24432/C5H029.

## License

Project code is released under the MIT License. The UCI dataset is distributed separately under CC BY 4.0 and is not committed to this repository.
