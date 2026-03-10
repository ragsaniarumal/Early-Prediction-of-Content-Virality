from pathlib import Path
from trendlens.simulate import generate_demo
from trendlens.data import load_demo
from trendlens.analysis import run_analysis

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    generate_demo(root / "data" / "demo")
    news, feedback = load_demo(root / "data" / "demo")
    summary = run_analysis(news, feedback, root / "artifacts")
    print(summary)
