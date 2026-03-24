from pathlib import Path
import pandas as pd
from trendlens.simulate import generate_demo
from trendlens.data import load_demo, merged_examples
from trendlens.features import add_viral_label, make_features


def _df(tmp_path):
    generate_demo(tmp_path, n_items_per_topic=12, seed=1)
    news, feedback = load_demo(tmp_path)
    return add_viral_label(merged_examples(news, feedback))


def test_demo_shape(tmp_path):
    df = _df(tmp_path)
    assert df["IDLink"].nunique() == 48
    assert len(df) == 48 * 3
    assert "TS144" in df.columns


def test_viral_label_is_segment_relative(tmp_path):
    df = _df(tmp_path)
    rates = df.groupby(["Platform", "Topic"])["viral"].mean()
    assert rates.between(0.15, 0.35).all()


def test_feature_windows_do_not_use_future_ts(tmp_path):
    df = _df(tmp_path)
    x20 = make_features(df, 20)
    x120 = make_features(df, 120)
    assert "early_popularity" in x20.columns
    assert not x20.equals(x120)


def test_uci_style_loader(tmp_path):
    from trendlens.data import load_uci
    data = tmp_path / "Data"
    data.mkdir()
    pd.DataFrame({
        "IDLink": [1], "Title": ["Story"], "Headline": ["Headline"],
        "Source": ["Source"], "Topic": ["economy"], "PublishDate": ["2016-01-01"],
        "SentimentTitle": [0.1], "SentimentHeadline": [0.2],
        "Facebook": [10], "GooglePlus": [2], "LinkedIn": [4]
    }).to_csv(data / "News_Final.csv", index=False)
    row = {"IDLink": 1, **{f"TS{i}": i for i in range(1, 145)}}
    pd.DataFrame([row]).to_csv(data / "Facebook_Economy.csv", index=False)
    news, feedback = load_uci(tmp_path)
    assert len(news) == 1
    assert len(feedback) == 1
    assert feedback.loc[0, "Platform"] == "Facebook"
