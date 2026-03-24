from trendlens.simulate import generate_demo
from trendlens.data import load_demo, merged_examples
from trendlens.lifecycle import trajectory_features, cluster_lifecycles, label_clusters


def test_trajectory_features_are_bounded(tmp_path):
    generate_demo(tmp_path, n_items_per_topic=10, seed=2)
    news, feedback = load_demo(tmp_path)
    df = merged_examples(news, feedback)
    feats = trajectory_features(df)
    assert feats["share_1h"].between(0, 1).all()
    assert feats["time_to_50"].between(1, 144).all()


def test_lifecycle_clustering_returns_all_rows(tmp_path):
    generate_demo(tmp_path, n_items_per_topic=12, seed=3)
    news, feedback = load_demo(tmp_path)
    df = merged_examples(news, feedback)
    labels, _, _, _, score = cluster_lifecycles(df, n_clusters=5)
    mapping = label_clusters(df, labels)
    assert len(labels) == len(df)
    assert len(mapping) == 5
    assert score > 0
