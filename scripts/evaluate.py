"""Evaluate saved model checkpoints or run evaluation on an experiment folder.

This script reads `final_results.json` files produced by scripts/train.py
and aggregates metrics across seeds.

Usage:
  python scripts/evaluate.py --results_dir ./results
"""

import os
import json
import argparse
import numpy as np


def find_final_results(results_dir):
    out = []
    for root, _, files in os.walk(results_dir):
        if 'final_results.json' in files:
            out.append(os.path.join(root, 'final_results.json'))
    return sorted(out)


def aggregate(results):
    metrics = {}
    for r in results:
        for k, v in r.items():
            if isinstance(v, (int, float)):
                metrics.setdefault(k, []).append(float(v))
    summary = {}
    for k, vals in metrics.items():
        summary[k] = {
            'mean': float(np.mean(vals)),
            'std': float(np.std(vals)),
            'n': int(len(vals)),
        }
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results_dir', type=str, required=True)
    args = parser.parse_args()

    paths = find_final_results(args.results_dir)
    if not paths:
        print(f"No final_results.json found under {args.results_dir}")
        return

    results = []
    for p in paths:
        with open(p, 'r') as f:
            r = json.load(f)
        r['_path'] = p
        results.append(r)

    summary = aggregate(results)

    print("Aggregated metrics:")
    for k, s in summary.items():
        print(f"  {k}: {s['mean']:.4f} ± {s['std']:.4f} (n={s['n']})")

    out_path = os.path.join(args.results_dir, 'aggregate_summary.json')
    with open(out_path, 'w') as f:
        json.dump({'summary': summary, 'files': paths}, f, indent=2)
    print(f"Wrote: {out_path}")


if __name__ == '__main__':
    main()
