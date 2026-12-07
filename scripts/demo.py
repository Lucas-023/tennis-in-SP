"""One-command demo of the end-to-end result, from the files shipped in the repo.

Default (no GPU, no download, ~15 s):
  1. estimate: difference estimator + bootstrap CI from the city-wide
     predictions (runs/city/y11m_city.csv) and the audit labels
  2. precision check: summary of the 200 hand-reviewed detections
  3. maps: static PNG + interactive HTML of the counted detections
  and prints the answer next to the value reported in docs/report.md.

--detect (GPU recommended; ~1 min on a V100, very slow on CPU):
  4. runs the released checkpoint on the 100 dev tiles shipped in
     data/annotation/dev/images and scores it against the dev labels
     (expected F1 0.923 at threshold 0.70).

Everything is written to runs/demo/ (the shipped results are not touched).
Each step calls the same pipeline script as the full run, so the demo
exercises the real code, not a copy.

Examples:
  python3 scripts/demo.py
  python3 scripts/demo.py --detect --device 0
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

PRED = "runs/city/y11m_city.csv"
LABELS = "data/annotation/audit/labels_adjudicated"
THRESHOLD = "0.70"
WEIGHTS = "models/y11m_1024_best.pt"
OUT = Path("runs/demo")
EXPECTED = {"estimate": 1486, "ci": (1320, 1706), "dev_f1": 0.923}


def run(step: str, cmd: list):
    """Run one pipeline script with this Python, echo the command and timing,
    and stop the demo if it fails."""
    print(f"\n=== {step}\n$ {' '.join(cmd)}", flush=True)
    t0 = time.time()
    r = subprocess.run([sys.executable] + cmd)
    if r.returncode != 0:
        sys.exit(f"step failed: {step} (exit code {r.returncode})")
    print(f"--- done in {time.time() - t0:.1f} s", flush=True)


def main():
    """Check the shipped inputs exist, run the steps, then print the estimate
    next to the value in docs/report.md (and the dev F1 with --detect)."""
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--detect", action="store_true",
                   help="also run the detector on the dev tiles and evaluate it")
    p.add_argument("--device", default="0", help="for --detect: '0' (GPU) or 'cpu'")
    args = p.parse_args()

    for f in (PRED, LABELS, WEIGHTS):
        if not Path(f).exists():
            sys.exit(f"missing {f}: run from the repository root")
    OUT.mkdir(parents=True, exist_ok=True)

    est_dir = OUT / "estimate"
    run("1/3 estimate (difference estimator + stratified bootstrap)",
        ["scripts/estimate_count.py", "--pred", PRED, "--labels", LABELS,
         "--threshold", THRESHOLD, "--out", str(est_dir)])
    run("2/3 precision check (200 hand-reviewed detections)",
        ["scripts/check_detections.py", "--pred", PRED, "--threshold", THRESHOLD,
         "--report"])
    run("3/3 maps",
        ["scripts/make_map.py", "--estimate-dir", str(est_dir),
         "--png", str(OUT / "courts_map.png"), "--html", str(OUT / "courts_map.html")])

    f1 = None
    if args.detect:
        dev_pred = OUT / "dev_pred.csv"
        cmd = ["scripts/predict_obb.py", "--weights", WEIGHTS,
               "--images", "data/annotation/dev/images", "--device", args.device,
               "--out", str(dev_pred)]
        if args.device != "cpu":
            cmd.append("--half")
        run("4a detector on the 100 dev tiles", cmd)
        run("4b evaluation on dev",
            ["scripts/evaluate_detections.py", "--pred", str(dev_pred),
             "--labels", "data/annotation/dev/labels", "--set", "dev",
             "--threshold", THRESHOLD, "--out", str(OUT / "eval_dev")])
        f1 = json.loads((OUT / "eval_dev" / "metrics.json").read_text())["best_f1"]["f1"]

    main_res = json.loads((est_dir / "estimate.json").read_text())["results"]["main"]
    est = main_res["total_difference"]
    lo, hi = main_res["total_difference_ci95"]
    print("\n" + "=" * 64)
    print(f"Outdoor tennis courts in São Paulo (2017): {est:,.0f} "
          f"(95% CI {lo:,.0f}-{hi:,.0f})")
    print(f"  expected (docs/report.md):         {EXPECTED['estimate']:,} "
          f"(95% CI {EXPECTED['ci'][0]:,}-{EXPECTED['ci'][1]:,})")
    if f1 is not None:
        print(f"Dev F1 of the released checkpoint:   {f1:.3f} "
              f"(expected {EXPECTED['dev_f1']}; fp16/CPU may differ in the 3rd decimal)")
    print(f"Outputs: {OUT}/ (estimate/estimate.md, courts_map.html, ...)")
    print("=" * 64)


if __name__ == "__main__":
    main()
