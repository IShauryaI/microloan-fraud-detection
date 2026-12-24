"""Run everything: read the loan files, build features, train, test and save.

    python -m src.pipeline "data/raw/*.csv"
"""

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from src import features, model


def run(source: str, folder: Path) -> dict:
    start = time.perf_counter()
    table = folder / "small_loans.parquet"
    data = features.build(source, table)
    data["seconds_to_build_features"] = round(time.perf_counter() - start, 1)
    trained, results = model.evaluate(pd.read_parquet(table))
    results = {"data": data, **results, "seconds_in_total": round(time.perf_counter() - start, 1)}
    model.save(trained, results, folder)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", help="pattern that matches the PPP CSV files")
    parser.add_argument("--out", type=Path, default=Path("output"))
    args = parser.parse_args()
    print(json.dumps(run(args.source, args.out), indent=2))


if __name__ == "__main__":
    main()
