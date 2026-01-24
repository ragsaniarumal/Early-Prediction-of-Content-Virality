from pathlib import Path
from trendlens.simulate import generate_demo

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    news, feedback = generate_demo(root / "data" / "demo")
    print(f"wrote {news}")
    print(f"wrote {feedback}")
