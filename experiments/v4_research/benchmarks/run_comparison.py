"""Run compared policies sequentially; do not modify production files mid-run."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmarks.benchmark import run

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--prefix", default="comparison")
    p.add_argument("--seconds", type=int, default=600)
    p.add_argument("--max-trials", type=int, default=12)
    args = p.parse_args()
    for policy in ("portfolio", "greedy", "graph"):
        run(policy, args.seconds, args.max_trials, args.prefix + "_" + policy, True)
