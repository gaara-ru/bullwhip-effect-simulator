"""Generates a reproducible synthetic customer demand series and writes it
to ``data/sample_demand.csv``.

Usage:
    python generate_data.py [--weeks 104] [--seed 42]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.demand import generate_customer_demand


def main() -> None:
    """CLI entry point: generates the sample demand series and writes it to CSV."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data/sample_demand.csv")
    parser.add_argument("--weeks", type=int, default=104)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--base", type=float, default=100.0)
    parser.add_argument("--trend", type=float, default=0.3)
    parser.add_argument("--season-amp", type=float, default=15.0)
    parser.add_argument("--noise-std", type=float, default=10.0)
    args = parser.parse_args()

    demand = generate_customer_demand(
        weeks=args.weeks,
        seed=args.seed,
        base=args.base,
        trend=args.trend,
        season_amp=args.season_amp,
        noise_std=args.noise_std,
    )
    df = pd.DataFrame({"week": range(args.weeks), "customer_demand": demand})

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Wrote {len(df)} weeks of synthetic demand to {out_path} (seed={args.seed})")


if __name__ == "__main__":
    main()
