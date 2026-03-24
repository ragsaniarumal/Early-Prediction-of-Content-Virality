from trendlens.simulate import generate_demo
from trendlens.data import load_demo, merged_examples
from trendlens.features import add_viral_label
from trendlens.models import chronological_split, evaluate_models


def test_split_is_chronological(tmp_path):
    generate_demo(tmp_path, n_items_per_topic=15, seed=4)
    news, feedback = load_demo(tmp_path)
    df = add_viral_label(merged_examples(news, feedback))
    train, test, _ = chronological_split(df)
    assert train["PublishDate"].max() <= test["PublishDate"].min()


def test_model_benchmark_runs(tmp_path):
    generate_demo(tmp_path, n_items_per_topic=30, seed=5)
    news, feedback = load_demo(tmp_path)
    df = add_viral_label(merged_examples(news, feedback))
    results, predictions, _ = evaluate_models(df, windows=(20, 60))
    assert len(results) == 6
    assert results["average_precision"].between(0, 1).all()
    assert not predictions.empty
