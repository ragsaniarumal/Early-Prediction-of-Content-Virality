from pathlib import Path
from trendlens.data import load_uci
from trendlens.analysis import run_analysis

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    news, feedback = load_uci(root / "data" / "raw" / "newspop")
    summary = run_analysis(news, feedback, root / "artifacts" / "uci")
    print(summary)
