"""Bootstrap confidence intervals for the experiments, resampling the 12 test databases.

The databases are resampled with replacement (10,000 times, seed 0); in each resample TP, FP and FN
are pooled over databases and runs, then the F1 is computed. Intervals are the 2.5 and 97.5 percentiles.
Paired differences use the same resamples for both configurations.

Usage (from any folder):
    python src/bootstrap_analysis.py                 # writes results/bootstrap_results.json
    python src/bootstrap_analysis.py --out my.json

Needs numpy. Same threshold, matching rules and pooling as evaluate.py.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import THRESHOLD, evaluate_pair
from normalize import CANONICAL_PATTERNS, load, resolve_patterns

REPO_ROOT = Path(__file__).resolve().parent.parent
N_RESAMPLES = 10_000
SEED = 0
RUNS = (1, 2, 3)
PROMPTS = ("base", "intermediate", "final")
REASONING = {"qwen": ["off"], "gemma": ["off", "medium"], "haiku": ["off", "medium"]}   # full prompt grid
OPUS = ["opus_base_low", "opus_intermediate_low", "opus_final_low", "opus_final_medium"]
CONFIGS = [f"{m}_{p}_{r}" for m, rs in REASONING.items() for p in PROMPTS for r in rs] + OPUS
METRICS = ("fields", "relationships", "detection", "e2e")


def f1(tp, fp, fn):
    """F1 from counts, also element-wise on arrays. NaN when there is nothing to count."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return 2 * tp / np.float64(2 * tp + fp + fn)


def load_ground_truths(root: Path) -> dict:
    files = {}
    for p in root.rglob("*_GT.json"):
        if not {".git", "predictions", "results", "outputs"} & set(p.relative_to(root).parts):
            files[p.name.split("_")[0]] = p
    if len(files) != 12:
        raise SystemExit(f"expected 12 ground truths under {root}, found {len(files)}")
    return {db: load(str(files[db])) for db in sorted(files, key=lambda d: int(re.search(r"\d+", d)[0]))}


def analyse(root: Path, config: str, gts: dict, idx: np.ndarray) -> dict:
    """Metrics, intervals, per-database and per-pattern scores of one configuration."""
    folder = root / "predictions" / config
    counts = {m: np.zeros((len(gts), 3)) for m in METRICS}           # rows: databases, columns: TP, FP, FN
    patterns = {p: np.zeros(3, dtype=int) for p in CANONICAL_PATTERNS}
    n = 0
    for i, (db, gt) in enumerate(gts.items()):
        for run in RUNS:
            files = list((folder / f"Run {run}").glob(f"{db}_*.json"))
            if len(files) != 1:
                raise SystemExit(f"{folder.name}, Run {run}, {db}: expected 1 prediction, found {len(files)}")
            pred = load(str(files[0]))
            row, _ = evaluate_pair(gt, pred)
            for m in METRICS:
                counts[m][i] += [row[f"{m}_tp"], row[f"{m}_fp"], row[f"{m}_fn"]]
            in_gt, in_pred = resolve_patterns(gt, THRESHOLD), resolve_patterns(pred, THRESHOLD)
            for p in CANONICAL_PATTERNS:
                a = {k for k, v in in_gt.items() if v == p}
                b = {k for k, v in in_pred.items() if v == p}
                patterns[p] += [len(a & b), len(b - a), len(a - b)]
            n += 1

    out = {"n": n}
    for m in METRICS:
        out[m] = round(float(f1(*counts[m].sum(0))), 3)
    for m in ("e2e", "relationships", "detection"):
        boot = f1(*counts[m][idx].sum(1).T)
        out[f"{m}_ci"] = [round(float(x), 3) for x in np.percentile(boot, [2.5, 97.5])]
    out["perdb"] = [round(float(f1(*c)), 3) for c in counts["e2e"]]
    out["perdb_rel"] = [round(float(f1(*c)), 3) for c in counts["relationships"]]
    out["dbmean"] = round(float(np.mean(out["perdb"])), 3)
    out["cls"] = {p: {"tp": int(tp), "fp": int(fp), "fn": int(fn),
                      "rec": round(float(tp / (tp + fn)), 3), "f1": round(float(f1(tp, fp, fn)), 3)}
                  for p, (tp, fp, fn) in patterns.items()}
    out["macroR"] = round(float(np.mean([tp / (tp + fn) for tp, _, fn in patterns.values()])), 3)
    out["macroF1"] = round(float(np.mean([f1(*c) for c in patterns.values()])), 3)
    out["e2eraw"] = counts["e2e"].tolist()
    return out


def comparisons() -> list[tuple[str, str]]:
    pairs = []
    for m, rs in REASONING.items():                                  # effect of the prompt
        for r in rs:
            pairs += [(f"{m}_{a}_{r}", f"{m}_{b}_{r}")
                      for a, b in (("base", "intermediate"), ("intermediate", "final"), ("base", "final"))]
    pairs += [("opus_base_low", "opus_intermediate_low"), ("opus_intermediate_low", "opus_final_low")]
    pairs += [(f"{m}_{p}_off", f"{m}_{p}_medium") for m in ("gemma", "haiku") for p in PROMPTS]   # reasoning
    pairs += [("qwen_final_off", "gemma_final_off"), ("qwen_intermediate_off", "gemma_intermediate_off"),   # model
              ("gemma_intermediate_medium", "haiku_intermediate_medium"),
              ("haiku_intermediate_medium", "opus_intermediate_low"), ("gemma_final_off", "haiku_final_off")]
    return pairs


def main() -> None:
    ap = argparse.ArgumentParser(description="Bootstrap confidence intervals over the 12 test databases")
    ap.add_argument("--root", type=Path, default=REPO_ROOT, help="repository root (default: found from this file)")
    ap.add_argument("--out", type=Path, default=None, help="default: <root>/results/bootstrap_results.json")
    a = ap.parse_args()
    out_path = a.out or a.root / "results" / "bootstrap_results.json"

    gts = load_ground_truths(a.root)
    idx = np.random.default_rng(SEED).integers(0, len(gts), (N_RESAMPLES, len(gts)))
    results = {}
    print(f"{'configuration':<28}{'fields':>8}{'rel':>8}{'detect':>8}{'e2e':>8}   e2e 95% CI")
    for c in CONFIGS:
        r = results[c] = analyse(a.root, c, gts, idx)
        print(f"{c:<28}" + "".join(f"{r[m]:>8.3f}" for m in METRICS) + "   [{:.3f}, {:.3f}]".format(*r["e2e_ci"]))

    print("\nPaired differences in e2e F1 (second minus first)")
    for first, second in comparisons():
        boot = [f1(*np.array(results[c]["e2eraw"])[idx].sum(1).T) for c in (first, second)]
        low, high = np.percentile(boot[1] - boot[0], [2.5, 97.5])
        diff = results[second]["e2e"] - results[first]["e2e"]
        print(f"{first} -> {second}: {diff:+.3f} [{low:+.3f}, {high:+.3f}]")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(f"\nsaved in {out_path}")


if __name__ == "__main__":
    main()
