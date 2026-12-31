"""Time series extrinsic regression experiments."""

from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    print("Notebook de rendu :", root / "notebook_rendu.ipynb")
    print("FreshPRINCE : src/tser_project/freshprince/benchmark_freshprince.ipynb")
    print("DrCIF : python src/tser_project/drcif/benchmark.py --baseline-only")
