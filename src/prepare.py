from __future__ import annotations

import argparse
from pathlib import Path

from datasets import prepare_learned_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare the router training sample for one dataset and seed.")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    if args.dataset == "glove10k":
        return
    out = prepare_learned_dataset(
        args.dataset, Path(args.data_root), max_samples=1_000_000, k=100, seed=args.seed
    )
    print(out)


if __name__ == "__main__":
    main()
