"""Simulation study: does estimate_count.py recover a KNOWN number of courts?

Builds synthetic cities on the real tile plan (same strata, same 22,182 tiles,
same audit design: 300 urban + 30 + 30 rural audit tiles) and runs the real
estimate_count.py on each, then reports bias, spread and 95 % CI coverage of
the three estimators.

Synthetic world (defaults roughly match what we expect in São Paulo):
  - courts per tile ~ negative binomial (clustered, like clubs), mean 0.25 in
    urban tiles, 0.03 in rural-with-buildings, 0.003 in rural-empty tiles;
  - an imperfect detector: each court found with probability --recall,
    plus Poisson(--fp-rate) false positives per tile (in every stratum, which
    is what makes the rural strata hard: there almost all detections are FPs).

What it showed (40 cities, recall 0.6, 0.04 FP/tile):
  difference  bias +1.7 % (se 1.4 %), CI coverage 0.97, CI width 41 %
  ratio       bias +4.7 % (se 1.5 %), CI coverage 0.95, CI width 44 %
  expansion   bias -0.5 % (se 2.4 %), CI coverage 0.97, CI width 61 %
and, earlier, that correcting the rural strata with the urban (or pooled)
precision/recall inflated the total by ~10 %: rural detections are mostly
false positives. Hence the per-stratum difference estimator.

Example:
  python3 scripts/simulate_estimator.py --reps 40 --out runs/simulation
"""

import argparse
import csv
import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np

FIELDS = ("tile_id,score,cls_name,cx_px,cy_px,w_px,h_px,angle_rad,poly_px,x_utm,y_utm,"
          "length_m,width_m,area_m2,aspect,in_core,in_city").split(",")


def box(cx, cy):
    """Flat 80 x 36 px box (a court at 0.3 m/px) around a centre, as 8 numbers."""
    return [cx - 40, cy - 18, cx + 40, cy - 18, cx + 40, cy + 18, cx - 40, cy + 18]


def make_city(rep, out: Path, plan, args):
    """Write one synthetic city on the real tile plan and return its true total.

    - True courts per tile: negative binomial with mean lam[stratum] and
      dispersion cluster_k (small k = most tiles empty, a few with many courts,
      like clubs).
    - Audit: the real design (300 urban + 30 + 30 rural tiles, random), with
      perfect labels.
    - Detector: each true court is found with probability `recall` (centre
      jittered by ~1 m), plus Poisson(fp_rate) false positives per tile.
    Output: pred.csv / pred.done / labels / sets.csv in the same formats as the
    real pipeline, so estimate_count.py runs on it unchanged."""
    rng, rnd = np.random.default_rng(rep), random.Random(rep)
    lam = {"urban": args.lam_urban, "rural_sample": args.lam_rural,
           "rural_unsampled": args.lam_rural, "rural_empty_sample": args.lam_empty,
           "rural_empty_unsampled": args.lam_empty}
    k = args.cluster_k
    truth = {r["tile_id"]: int(rng.negative_binomial(k, k / (k + lam[r["status"]])))
             for r in plan}
    processed = [r["tile_id"] for r in plan
                 if r["status"] in ("urban", "rural_sample", "rural_empty_sample")]
    by = {}
    for r in plan:
        by.setdefault(r["status"], []).append(r["tile_id"])
    audit = (rnd.sample(sorted(by["urban"]), 300) + rnd.sample(sorted(by["rural_sample"]), 30)
             + rnd.sample(sorted(by["rural_empty_sample"]), 30))
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "sets.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tile_id", "set", "stratum", "status"])
        w.writerows([t, "audit", "", ""] for t in audit)
    lab = out / "labels"
    lab.mkdir(exist_ok=True)
    auds = set(audit)
    with open(out / "pred.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for t in processed:
            # Positions inside the tile core (px x < 890, y > 134), so counts are per core.
            pts = [(rng.uniform(50, 850), rng.uniform(180, 980)) for _ in range(truth[t])]
            dets = [(x + rng.normal(0, 3), y + rng.normal(0, 3)) for x, y in pts
                    if rng.random() < args.recall]
            dets += [(rng.uniform(50, 850), rng.uniform(180, 980))
                     for _ in range(rng.poisson(args.fp_rate))]
            for x, y in dets:
                w.writerow(dict(tile_id=t, score=0.9, cls_name="tennis court", cx_px=x, cy_px=y,
                                w_px=80, h_px=36, angle_rad=0,
                                poly_px=" ".join(map(str, box(x, y))), x_utm=0, y_utm=0,
                                length_m=24, width_m=11, area_m2=264, aspect=2.2,
                                in_core=1, in_city=1))
            if t in auds:
                (lab / f"{t}.txt").write_text("".join(
                    "0 " + " ".join(f"{v / 1024:.6f}" for v in box(x, y)) + "\n" for x, y in pts))
    (out / "pred.done").write_text("\n".join(processed) + "\n")
    return sum(truth.values())


def main():
    """For each replicate: make a city, run estimate_count.py on it, compare the
    three estimates with the truth. Summary: mean relative error (bias), its
    standard error, CI coverage and width."""
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--plan", default="data/tile_plan/tiles.csv")
    p.add_argument("--out", default="runs/simulation")
    p.add_argument("--reps", type=int, default=40)
    p.add_argument("--bootstrap", type=int, default=500)
    p.add_argument("--recall", type=float, default=0.6)
    p.add_argument("--fp-rate", type=float, default=0.04, help="false positives per tile")
    p.add_argument("--lam-urban", type=float, default=0.25)
    p.add_argument("--lam-rural", type=float, default=0.03)
    p.add_argument("--lam-empty", type=float, default=0.003)
    p.add_argument("--cluster-k", type=float, default=0.3,
                   help="negative binomial dispersion (smaller = more clustered)")
    args = p.parse_args()

    plan = list(csv.DictReader(open(args.plan)))
    out = Path(args.out)
    script = Path(__file__).with_name("estimate_count.py")
    rows = []
    for rep in range(1, args.reps + 1):
        d = out / f"city_{rep:03d}"
        truth = make_city(rep, d, plan, args)
        subprocess.run([sys.executable, str(script), "--pred", str(d / "pred.csv"),
                        "--labels", str(d / "labels"), "--sets", str(d / "sets.csv"),
                        "--plan", args.plan, "--out", str(d / "est"), "--threshold", "0.5",
                        "--bootstrap", str(args.bootstrap), "--seed", str(rep)],
                       check=True, capture_output=True)
        e = json.loads((d / "est" / "estimate.json").read_text())["results"]["main"]
        row = {"rep": rep, "truth": truth}
        for k in ("difference", "ratio", "expansion"):
            lo, hi = e[f"total_{k}_ci95"]
            row.update({k: e[f"total_{k}"], f"{k}_lo": lo, f"{k}_hi": hi})
        rows.append(row)
        print(f"city {rep:3d}: truth {truth:5d} | difference {row['difference']:7.0f} "
              f"[{row['difference_lo']:.0f}, {row['difference_hi']:.0f}]")

    summary = {"settings": vars(args)}
    lines = ["| Estimator | Mean relative error | (s.e.) | SD | 95 % CI coverage | Mean CI width |",
             "|---|---|---|---|---|---|"]
    for k in ("difference", "ratio", "expansion"):
        rel = np.array([r[k] / r["truth"] - 1 for r in rows])
        cov = np.mean([r[f"{k}_lo"] <= r["truth"] <= r[f"{k}_hi"] for r in rows])
        width = np.mean([(r[f"{k}_hi"] - r[f"{k}_lo"]) / r["truth"] for r in rows])
        summary[k] = {"mean_rel_error": rel.mean(), "se": rel.std() / np.sqrt(len(rel)),
                      "sd": rel.std(), "coverage": cov, "ci_width": width}
        lines.append(f"| {k} | {rel.mean():+.3f} | {rel.std() / np.sqrt(len(rel)):.3f} | "
                     f"{rel.std():.3f} | {cov:.2f} | {width:.2f} |")
    with open(out / "simulation.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
