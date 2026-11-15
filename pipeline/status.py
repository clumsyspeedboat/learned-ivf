"""Print done/failed/pending per study and method from the stamps."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign-root", required=True)
    a = ap.parse_args()
    root = Path(a.campaign_root)
    tsv = root / "plan" / "cells.tsv"
    if not tsv.exists():
        print(f"no plan at {tsv}; run `make plan`")
        return
    counts: dict = defaultdict(lambda: [0, 0, 0])
    failed = []
    for line in tsv.read_text().splitlines()[1:]:
        study, ds, method, seed, _prof, stamp, _deps = line.split("\t")
        c = counts[(study, method)]
        if Path(stamp).exists():
            c[0] += 1
        elif Path(stamp + ".failed").exists():
            c[1] += 1
            failed.append((study, ds, method, seed, stamp))
        else:
            c[2] += 1
    tot = [0, 0, 0]
    print(f"{'study':14s} {'method':30s} done failed pending")
    for (study, method), c in sorted(counts.items()):
        print(f"{study:14s} {method:30s} {c[0]:4d} {c[1]:6d} {c[2]:7d}")
        tot = [x + y for x, y in zip(tot, c)]
    print(f"TOTAL: {tot[0]} done, {tot[1]} failed, {tot[2]} pending")
    for study, ds, method, seed, stamp in failed:
        first = (Path(stamp + ".failed").read_text().splitlines() or [""])[0]
        slug = Path(stamp).parent.name
        log = root / "logs" / "cells" / study / ds / f"{slug}-seed{seed}.log"
        print(f"FAILED {study}/{ds}/{method}/seed{seed}: {first} (log {log})")


if __name__ == "__main__":
    main()
