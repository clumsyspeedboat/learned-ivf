from __future__ import annotations

import argparse
from pathlib import Path

from datasets import prepare_learned_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare the router training sample for one dataset and seed.")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--labels", action="store_true",
                        help="also compute (or verify the sha256 of) the exact full-corpus router labels")
    args = parser.parse_args()
    if args.dataset in ("glove10k", "sift10k"):
        return
    out = prepare_learned_dataset(
        args.dataset, Path(args.data_root), max_samples=1_000_000, k=100, seed=args.seed
    )
    print(out)
    if args.labels:
        from datasets import compute_full_corpus_labels, verify_full_labels

        path = compute_full_corpus_labels(args.dataset, Path(args.data_root), seed=args.seed)
        print(f"labels {path} sha256={verify_full_labels(args.dataset, Path(args.data_root), seed=args.seed)}")


if __name__ == "__main__":
    main()
