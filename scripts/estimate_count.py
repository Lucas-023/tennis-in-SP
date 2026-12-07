"""Turn city-wide detections into an estimate of the number of outdoor tennis
courts in São Paulo, with a bootstrap confidence interval.

Inputs
  --pred    predict_obb.py output over ALL downloaded tiles (audit tiles included)
  --labels  audit labels (YOLO-OBB), --sets / --plan as elsewhere
  detection filters (threshold, area, aspect) chosen on the dev set, never on
  the audit set.

Notation (per stratum s): N_s tiles in the city, n_s tiles processed (all of
them in the urban stratum, a random sample in the two rural strata), D_s the
number of filtered detections whose centre lies in a processed tile's core.

1) Main estimator: model-assisted DIFFERENCE estimator, per stratum.
   On the audit tiles of stratum s (random, exhaustively labelled) measure the
   average error of the model per tile, y_i - x_i (true minus predicted courts
   in the tile core). Then
       total_s = N_s * ( D_s / n_s  +  mean_audit_s(y - x) ).
   In words: the model's count per tile, plus the average correction per tile
   measured where we know the truth. It is design-unbiased whatever the
   detector's errors (simple random audit sample within each stratum), and its
   variance is that of the residuals y - x, small when the model tracks the
   truth. Each stratum uses ITS OWN audit tiles: in forest/water almost every
   detection is a false positive, so a correction learned in the city would
   multiply those false positives instead of removing them (found in the
   simulation study, see docs).

2) Secondary: RATIO estimator (the "precision / recall" correction),
       c_s = sum(true) / sum(pred) = (TP+FN)/(TP+FP) = precision/recall,
       total_s = N_s * (D_s / n_s) * c_s.
   Intuitive but biased upwards with rare, clustered courts (E[1/X] > 1/E[X]);
   ~+5 % in the simulation. Falls back to (1) where sum(pred) = 0.
   Check: pure EXPANSION estimator, model-free,
       total_s = N_s * mean_audit_s(y).
   Unbiased but much noisier (courts are rare and clustered), and it inherits
   any luck of the audit draw, which (1) corrects with the model's count on
   every tile.

3) Uncertainty: stratified bootstrap (default 2000 replicates) that resamples
   TILES, not courts, because courts cluster in clubs: the audit tiles within
   each stratum (-> the corrections and the expansion estimate) and, for rural
   strata, the processed sample tiles (-> D_s). Percentile 95 % interval.
   If a rural stratum has no detection and no labelled court, its total is 0
   and the rule-of-three bound 3 * N_s / n_s is reported next to it.

4) Definitions (sensitivity), by which label classes count as courts:
     main         tennis_court + multiuso + uncertain (as in the guidelines)
     no_uncertain tennis_court + multiuso
     strict       tennis_court only
   Labels outside the chosen classes are treated as non-courts (a detection on
   them is a false positive).

5) Optional 2017 -> 2020 change: if --labels-2020 (the audit tiles labelled on
   the 2020 imagery) is given, f = sum(true 2020) / sum(true 2017) over the audit
   tiles, bootstrapped jointly, and a 2020 estimate = 2017 estimate * f.

Outputs in --out: estimate.json, estimate.md (report table), detections.geojson
(kept detections, WGS84, for the map), audit_tiles.csv.

Example:
  python3 scripts/estimate_count.py --pred runs/city/y11m_1024.csv \\
      --labels data/annotation/audit/labels --threshold 0.40 \\
      --min-area 150 --max-area 450 --min-aspect 1.6 --max-aspect 3.0 \\
      --out runs/estimate/y11m_1024
"""

import argparse
import csv
import json
import logging
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from evaluate_detections import match_tile, read_labels

DEFINITIONS = {"main": {0, 1, 2}, "no_uncertain": {0, 1}, "strict": {0}}
STRATA = {"urban": "urban", "rural_sample": "rural_built", "rural_unsampled": "rural_built",
          "rural_empty_sample": "rural_empty", "rural_empty_unsampled": "rural_empty"}
log = logging.getLogger("estimate")


def load_inputs(args):
    """Read the tile plan, the audit tile ids, the processed tiles (<pred>.done)
    and the detections kept by the filters (score >= threshold, optional
    area/aspect, centre inside the city), grouped by tile."""
    with open(args.plan) as f:
        plan = {r["tile_id"]: r for r in csv.DictReader(f)}
    with open(args.sets) as f:
        audit = [r["tile_id"] for r in csv.DictReader(f) if r["set"] == "audit"]
    done = set()
    done_file = Path(args.pred).with_suffix(".done")
    if done_file.exists():
        done = set(done_file.read_text().split())
    dets = defaultdict(list)
    with open(args.pred) as f:
        for r in csv.DictReader(f):
            done.add(r["tile_id"])
            if (float(r["score"]) >= args.threshold
                    and args.min_area <= float(r["area_m2"]) <= args.max_area
                    and args.min_aspect <= float(r["aspect"]) <= args.max_aspect
                    and r["in_city"] == "1"):
                dets[r["tile_id"]].append(r)
    return plan, audit, done, dets


def audit_table(audit, plan, dets, labels_dir, args, positive):
    """Per audit tile: stratum, predicted (x) and true (y) counts in the core.

    Uses the same matching as evaluate_detections.match_tile (centres within
    5 m, core only), so TP/FP/FN are also available; `positive` is the set of
    label classes that count as courts under the definition being estimated."""
    rows = []
    for t in audit:
        r = plan[t]
        core = ((0.0, (float(r["core_xmax"]) - float(r["xmin"])) / args.res),
                ((float(r["ymax"]) - float(r["core_ymax"])) / args.res, args.tile_px))
        gts = [(0, cx, cy, poly) for c, cx, cy, poly in
               read_labels(labels_dir / f"{t}.txt", args.tile_px) if c in positive]
        d = [(float(x["score"]), float(x["cx_px"]), float(x["cy_px"]), None) for x in dets.get(t, [])]
        ev = match_tile(d, gts, args.match_m / args.res, core)
        tp, fp, fn = (sum(e[0] == k for e in ev) for k in ("TP", "FP", "FN"))
        rows.append({"tile_id": t, "stratum": STRATA[r["status"]],
                     "pred": tp + fp, "true": tp + fn, "TP": tp, "FP": fp, "FN": fn})
    return rows


def point_estimate(audit_rows, strata, rng=None):
    """Difference, ratio and expansion estimates per stratum and in total.

    strata[s] = dict(N = tiles in the city, n = processed tiles,
                     D_tiles = detections per processed tile, core only).
    Per stratum, with x/y the predicted/true counts of its audit tiles:
      difference = N * (D/n + mean(y - x))   (main estimate)
      ratio      = N * (D/n) * sum(y)/sum(x)
      expansion  = N * mean(y)               (ignores the model)
    With rng this is one bootstrap replicate: the audit tiles of each stratum
    are resampled with replacement, and so are the processed tiles of the rural
    strata (which are samples); the urban stratum is a census, so its D is
    fixed."""
    by_s = defaultdict(list)
    for r in audit_rows:
        by_s[r["stratum"]].append(r)
    if rng is not None:
        by_s = {s: [rows[i] for i in rng.integers(0, len(rows), len(rows))]
                for s, rows in by_s.items() if rows}
    out = {}
    for s, st in strata.items():
        d = np.asarray(st["D_tiles"], dtype=float)
        if rng is not None and s != "urban" and len(d):
            d = d[rng.integers(0, len(d), len(d))]
        D = d.sum()
        xbar = D / st["n"] if st["n"] else float("nan")
        a = by_s.get(s, [])
        x = np.array([r["pred"] for r in a], dtype=float)
        y = np.array([r["true"] for r in a], dtype=float)
        if len(a):
            # Not clipped at 0: a slightly negative stratum estimate (noise around
            # ~0 courts) keeps the total unbiased; clipping biased it upwards.
            diff = st["N"] * (xbar + (y - x).mean())
            c = y.sum() / x.sum() if x.sum() else float("nan")
            ratio_est = st["N"] * xbar * c if x.sum() else diff
            expansion = st["N"] * y.mean()
        else:
            diff = ratio_est = expansion = c = float("nan")
        out[s] = {"difference": diff, "ratio": ratio_est, "expansion": expansion,
                  "c": c, "D": D}
    out["total"] = {k: sum(out[s][k] for s in strata)
                    for k in ("difference", "ratio", "expansion")}
    return out


def ci(values):
    """Percentile 95 % interval of bootstrap replicates (NaNs dropped)."""
    v = np.asarray([x for x in values if not math.isnan(x)])
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else [None, None]


def main():
    """Build the strata and the audit table, then for each court definition
    compute the point estimate and its bootstrap CI; write estimate.json,
    estimate.md, audit_tiles.csv and detections.geojson."""
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pred", required=True)
    p.add_argument("--labels", required=True, help="audit labels (2017 imagery)")
    p.add_argument("--labels-2020", help="audit labels on the 2020 imagery (optional)")
    p.add_argument("--sets", default="data/annotation/sets.csv")
    p.add_argument("--plan", default="data/tile_plan/tiles.csv")
    p.add_argument("--out", required=True)
    p.add_argument("--threshold", type=float, required=True, help="chosen on dev")
    p.add_argument("--min-area", type=float, default=0.0)
    p.add_argument("--max-area", type=float, default=1e9)
    p.add_argument("--min-aspect", type=float, default=0.0)
    p.add_argument("--max-aspect", type=float, default=1e9)
    p.add_argument("--match-m", type=float, default=5.0)
    p.add_argument("--res", type=float, default=0.3)
    p.add_argument("--tile-px", type=int, default=1024)
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(),
                                  logging.FileHandler(out / "estimate.log")])

    plan, audit, done, dets = load_inputs(args)
    missing = [t for t in audit if t not in done]
    if missing:
        log.warning("%d audit tiles were not run through the model: excluded", len(missing))
    audit = [t for t in audit if t in done]
    unlabelled = [t for t in audit if not (Path(args.labels) / f"{t}.txt").exists()]
    if unlabelled:
        raise SystemExit(f"{len(unlabelled)} audit tiles have no label file (e.g. "
                         f"{unlabelled[:3]}); every audit tile must be reviewed, "
                         f"empty file = no court")

    # Strata: N from the plan, n = processed tiles, detections per processed tile (core only).
    strata = {}
    for s in ("urban", "rural_built", "rural_empty"):
        ids = [t for t, r in plan.items() if STRATA[r["status"]] == s]
        proc = [t for t in ids if t in done]
        D_tiles = [sum(x["in_core"] == "1" for x in dets.get(t, [])) for t in proc]
        strata[s] = {"N": len(ids), "n": len(proc), "D_tiles": D_tiles}
        log.info("stratum %-11s N=%5d processed n=%5d detections D=%d", s, len(ids),
                 len(proc), sum(D_tiles))
    expected_urban = sum(1 for r in plan.values() if r["status"] == "urban")
    if strata["urban"]["n"] < expected_urban:
        log.warning("urban stratum not fully processed (%d/%d tiles): the estimate "
                    "extrapolates", strata["urban"]["n"], expected_urban)

    rng = np.random.default_rng(args.seed)
    results = {}
    for name, positive in DEFINITIONS.items():
        rows = audit_table(audit, plan, dets, Path(args.labels), args, positive)
        est = point_estimate(rows, strata)
        # bootstrap: the same estimate recomputed on resampled tiles; the 2.5 and
        # 97.5 percentiles of the replicates give the 95 % CI
        boots = [point_estimate(rows, strata, rng) for _ in range(args.bootstrap)]
        tp, fp, fn = (sum(r[k] for r in rows) for k in ("TP", "FP", "FN"))
        res = {
            "audit": {"tiles": len(rows), "true": tp + fn, "pred": tp + fp, "TP": tp,
                      "FP": fp, "FN": fn,
                      "precision": tp / (tp + fp) if tp + fp else None,
                      "recall": tp / (tp + fn) if tp + fn else None},
            "ratio_correction_c": {s: est[s]["c"] for s in strata},
            **{f"total_{k}": est["total"][k] for k in ("difference", "ratio", "expansion")},
            **{f"total_{k}_ci95": ci([b["total"][k] for b in boots])
               for k in ("difference", "ratio", "expansion")},
            "strata": {s: {"N": strata[s]["N"], "n": strata[s]["n"], "D": est[s]["D"],
                           "difference": est[s]["difference"],
                           "difference_ci95": ci([b[s]["difference"] for b in boots]),
                           "ratio": est[s]["ratio"],
                           "rule_of_three_upper": (3 * strata[s]["N"] / strata[s]["n"]
                                                   if s != "urban" and strata[s]["n"]
                                                   and est[s]["D"] == 0 else None)}
                       for s in strata},
        }
        if args.labels_2020:
            l20 = audit_table(audit, plan, {}, Path(args.labels_2020), args, positive)
            t17 = np.array([r["true"] for r in rows], dtype=float)
            t20 = np.array([r["true"] for r in l20], dtype=float)
            f = t20.sum() / t17.sum() if t17.sum() else float("nan")
            idx = [rng.integers(0, len(t17), len(t17)) for _ in range(args.bootstrap)]
            fb = [t20[i].sum() / t17[i].sum() if t17[i].sum() else float("nan") for i in idx]
            res["change_2017_2020"] = {
                "factor": f, "factor_ci95": ci(fb),
                "total_2020": est["total"]["difference"] * f,
                "total_2020_ci95": ci([b["total"]["difference"] * fb[k]
                                       for k, b in enumerate(boots)]),
                "appeared_or_gone_tiles": int((t17 != t20).sum())}
        results[name] = res
        if name == "main":
            with open(out / "audit_tiles.csv", "w", newline="") as fcsv:
                w = csv.DictWriter(fcsv, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
        lo, hi = res["total_difference_ci95"]
        log.info("[%s] estimate %.0f (95%% CI %.0f-%.0f) | ratio %.0f | expansion %.0f | "
                 "audit P=%.3f R=%.3f", name, res["total_difference"], lo or 0, hi or 0,
                 res["total_ratio"], res["total_expansion"],
                 res["audit"]["precision"] or 0, res["audit"]["recall"] or 0)

    filters = {k: getattr(args, k) for k in ("threshold", "min_area", "max_area",
                                             "min_aspect", "max_aspect", "match_m")}
    (out / "estimate.json").write_text(json.dumps(
        {"pred": args.pred, "labels": args.labels, "filters": filters,
         "bootstrap": args.bootstrap, "seed": args.seed, "definitions":
         {k: sorted(v) for k, v in DEFINITIONS.items()}, "results": results}, indent=2))
    write_report(out / "estimate.md", results, filters, args)
    write_geojson(out / "detections.geojson", dets, plan, args.res)
    log.info("wrote %s", out)


def write_report(path, results, filters, args):
    """estimate.md: the totals per definition and the per-stratum table."""
    def f(x):
        return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:,.0f}"
    lines = ["# Estimate: outdoor tennis courts in São Paulo (2017 imagery)", "",
             f"Predictions: `{args.pred}`  ", f"Filters: `{filters}`  ",
             f"Bootstrap: {args.bootstrap} replicates (tiles resampled within strata)", "",
             "| Definition | Estimate (difference) | 95 % CI | Ratio (P/R) | Expansion (no model) | 95 % CI | Audit precision | Audit recall |",
             "|---|---|---|---|---|---|---|---|"]
    for name, r in results.items():
        a = r["audit"]
        lines.append(f"| {name} | **{f(r['total_difference'])}** | "
                     f"{f(r['total_difference_ci95'][0])}–{f(r['total_difference_ci95'][1])} | "
                     f"{f(r['total_ratio'])} | {f(r['total_expansion'])} | "
                     f"{f(r['total_expansion_ci95'][0])}–{f(r['total_expansion_ci95'][1])} | "
                     f"{a['precision'] or 0:.3f} | {a['recall'] or 0:.3f} |")
    lines += ["", "## By stratum (main definition)", "",
              "| Stratum | N tiles | Processed | Detections | Estimate | 95 % CI | Rule-of-three bound |",
              "|---|---|---|---|---|---|---|"]
    for s, v in results["main"]["strata"].items():
        lines.append(f"| {s} | {v['N']:,} | {v['n']:,} | {f(v['D'])} | {f(v['difference'])} | "
                     f"{f(v['difference_ci95'][0])}–{f(v['difference_ci95'][1])} | "
                     f"{f(v['rule_of_three_upper'])} |")
    ch = results["main"].get("change_2017_2020")
    if ch:
        lines += ["", "## 2017 → 2020", "",
                  f"Change factor {ch['factor']:.3f} (95 % CI {ch['factor_ci95'][0]:.3f}–"
                  f"{ch['factor_ci95'][1]:.3f}); 2020 estimate **{f(ch['total_2020'])}** "
                  f"({f(ch['total_2020_ci95'][0])}–{f(ch['total_2020_ci95'][1])})."]
    path.write_text("\n".join(lines) + "\n")


def write_geojson(path, dets, plan, res=0.3):
    """detections.geojson: the counted detections (core only) as WGS84 polygons
    (pixel -> UTM with the tile origin, then UTM 23S -> lon/lat), for the map."""
    from pyproj import Transformer
    tr = Transformer.from_crs(31983, 4326, always_xy=True)
    feats = []
    for t, rows in dets.items():
        r0 = plan[t]
        x0, y1 = float(r0["xmin"]), float(r0["ymax"])
        for r in rows:
            if r["in_core"] != "1":
                continue
            v = [float(a) for a in r["poly_px"].split()]
            ring = [tr.transform(x0 + v[i] * res, y1 - v[i + 1] * res) for i in range(0, 8, 2)]
            ring.append(ring[0])
            feats.append({"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring]},
                          "properties": {"tile_id": t, "score": float(r["score"]),
                                         "stratum": STRATA[r0["status"]],
                                         "length_m": float(r["length_m"]),
                                         "width_m": float(r["width_m"])}})
    path.write_text(json.dumps({"type": "FeatureCollection", "features": feats}))


if __name__ == "__main__":
    main()
