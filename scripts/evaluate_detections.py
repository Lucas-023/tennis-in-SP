"""Compare detections (predict_obb.py) with manual labels and measure P/R/F1.

Matching rule (counting-oriented): a detection matches a labelled court when
their centres are within --match-m metres (default 5 m, ~1/5 of a court's
length). Greedy, highest score first, one-to-one. For counting, what matters is
"one detection per court", not the exact box overlap; OBB mAP50 is reported
separately by Ultralytics' own val if needed.

Core rule: matching is done on the whole tile, but only objects whose centre
lies in the tile's core are scored (TP/FP/FN). This is the same rule used for
the final count, so the measured precision/recall apply directly to it.

Labels: YOLO-OBB txt per tile (<tile_id>.txt), classes as in
docs/annotation_guidelines.md:
  0 tennis_court, 1 tennis_court_multiuso, 2 tennis_court_uncertain.
By default class 2 is an "ignore" region (like PASCAL VOC "difficult"): a
detection on it is neither TP nor FP, and missing it is not a FN.
--uncertain-as-positive counts it as a normal court (sensitivity analysis).
A tile listed in the set without a label file counts as "zero courts".

Filters on detections (geometric, tuned on dev): --min-area/--max-area (m2),
--min-aspect/--max-aspect, and --in-city.

Outputs in --out: metrics.json (threshold sweep, best-F1 threshold), pr_curve.png,
per_tile.csv (at the chosen threshold), errors/ (crops of FP and FN for the
error analysis).

Example:
  python3 scripts/evaluate_detections.py --pred runs/baseline/yolo11m_dev.csv \\
      --labels data/annotation/dev/labels --set dev --out runs/baseline/eval_m_dev
"""

import argparse
import csv
import json
import logging
from pathlib import Path

import numpy as np

log = logging.getLogger("evaluate")


def read_labels(path: Path, px: int):
    """[(cls, cx, cy, poly)] in pixels from a YOLO-OBB txt file."""
    out = []
    if not path.exists():
        return out
    for line in path.read_text().split("\n"):
        v = line.split()
        if len(v) != 9:
            continue
        pts = np.array([float(a) for a in v[1:]]).reshape(4, 2) * px
        out.append((int(v[0]), pts[:, 0].mean(), pts[:, 1].mean(), pts))
    return out


def match_tile(dets, gts, radius_px, core):
    """Match the detections of one tile to its labelled courts, by centre distance.

    dets: [(score, cx, cy, poly)], gts: [(cls, cx, cy, poly)], in pixels;
    cls == -1 marks an `uncertain` court that is ignored in the scores.
    Greedy and one-to-one: detections are taken from the highest score down,
    and each takes the nearest still-unused label within radius_px (5 m). A
    label can be matched only once, so two boxes on one court give 1 TP + 1 FP.

    Only objects whose centre is in the tile core are scored (the same rule as
    the city-wide count), so a court in the overlap is scored only in the tile
    that counts it:
      TP  detection matched to a label in the core
      IGN detection matched to an `uncertain` label (neither TP nor FP)
      FP  unmatched detection in the core
      FN  unmatched label in the core (uncertain labels are never FN)
    Returns [(kind, item)]."""
    (x0, x1), (y0, y1) = core

    def in_core(cx, cy):
        return x0 <= cx < x1 and y0 <= cy < y1

    used = [False] * len(gts)
    events = []
    for d in sorted(dets, key=lambda d: -d[0]):
        best, best_dist = None, radius_px
        for k, g in enumerate(gts):
            if used[k]:
                continue
            dist = ((d[1] - g[1]) ** 2 + (d[2] - g[2]) ** 2) ** 0.5
            if dist <= best_dist:
                best, best_dist = k, dist
        if best is None:
            if in_core(d[1], d[2]):
                events.append(("FP", d))
        else:
            used[best] = True
            g = gts[best]
            if in_core(g[1], g[2]):
                events.append(("IGN" if g[0] == -1 else "TP", d))
    for k, g in enumerate(gts):
        if not used[k] and in_core(g[1], g[2]) and g[0] != -1:
            events.append(("FN", g))
    return events


def prf(tp, fp, fn):
    """Precision, recall and F1 (NaN when undefined, e.g. no detections)."""
    p = tp / (tp + fp) if tp + fp else float("nan")
    r = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * p * r / (p + r) if p + r and not np.isnan(p + r) else float("nan")
    return p, r, f1


def save_crops(events, tiles_dir: Path, out: Path, res: float, max_n: int = 60):
    """Save a 60 x 60 m crop around each FP (magenta box) and FN (cyan box), at
    most max_n of each, for the error analysis (errors/FP_*.jpg, FN_*.jpg)."""
    from PIL import Image, ImageDraw
    out.mkdir(parents=True, exist_ok=True)
    half = int(30 / res)  # 60 m window
    for kind in ("FP", "FN"):
        items = [e for e in events if e[0] == kind][:max_n]
        for n, (_, tid, item) in enumerate(items):
            img_path = tiles_dir / f"{tid}.jpg"
            if not img_path.exists():
                continue
            im = Image.open(img_path).convert("RGB")
            d = ImageDraw.Draw(im)
            poly = item[3]
            d.polygon([tuple(p) for p in poly], outline=(255, 0, 255) if kind == "FP"
                      else (0, 255, 255), width=3)
            cx, cy = item[1], item[2]
            im.crop((int(cx - half), int(cy - half), int(cx + half), int(cy + half))).save(
                out / f"{kind}_{n:03d}_{tid}.jpg")


def main():
    """Load the set's tiles, labels and predictions; score every threshold from
    0.05 to 0.95 (sweep, best F1, PR curve); then, at the chosen threshold, write
    per-tile TP/FP/FN and the error crops."""
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pred", required=True, help="CSV from predict_obb.py")
    p.add_argument("--labels", required=True, help="folder with <tile_id>.txt (YOLO-OBB)")
    p.add_argument("--sets", default="data/annotation/sets.csv")
    p.add_argument("--set", required=True, choices=["audit", "dev"])
    p.add_argument("--plan", default="data/tile_plan/tiles.csv")
    p.add_argument("--images", help="tile images, for FP/FN crops "
                                    "(default data/annotation/<set>/images)")
    p.add_argument("--out", required=True)
    p.add_argument("--res", type=float, default=0.3)
    p.add_argument("--tile-px", type=int, default=1024)
    p.add_argument("--match-m", type=float, default=5.0)
    p.add_argument("--min-area", type=float, default=0.0)
    p.add_argument("--max-area", type=float, default=1e9)
    p.add_argument("--min-aspect", type=float, default=0.0)
    p.add_argument("--max-aspect", type=float, default=1e9)
    p.add_argument("--in-city", action="store_true", help="drop detections outside the city")
    p.add_argument("--uncertain-as-positive", action="store_true")
    p.add_argument("--threshold", type=float,
                   help="threshold for per_tile.csv and crops (default: best F1)")
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(),
                                  logging.FileHandler(out / "evaluate.log")])

    with open(args.sets) as f:
        tile_ids = [r["tile_id"] for r in csv.DictReader(f) if r["set"] == args.set]
    with open(args.plan) as f:
        plan = {r["tile_id"]: r for r in csv.DictReader(f)}
    with open(args.pred) as f:
        preds = list(csv.DictReader(f))
    predicted_tiles = {r["tile_id"] for r in preds}
    done_file = Path(args.pred).with_suffix(".done")
    if done_file.exists():
        predicted_tiles |= set(done_file.read_text().split())
    missing_pred = [t for t in tile_ids if t not in predicted_tiles]
    if missing_pred:
        log.warning("%d tiles of the set were not run through the model; they are "
                    "skipped", len(missing_pred))
    tile_ids = [t for t in tile_ids if t in predicted_tiles]
    no_label = [t for t in tile_ids if not (Path(args.labels) / f"{t}.txt").exists()]
    if no_label:
        log.warning("%d tiles have no label file: counted as zero courts", len(no_label))

    kept = [r for r in preds
            if args.min_area <= float(r["area_m2"]) <= args.max_area
            and args.min_aspect <= float(r["aspect"]) <= args.max_aspect
            and (not args.in_city or r["in_city"] == "1")]
    by_tile = {}
    for r in kept:
        poly = np.array([float(v) for v in r["poly_px"].split()]).reshape(4, 2)
        by_tile.setdefault(r["tile_id"], []).append(
            (float(r["score"]), float(r["cx_px"]), float(r["cy_px"]), poly))

    radius = args.match_m / args.res
    gts_by_tile, n_gt_cls = {}, {0: 0, 1: 0, 2: 0}
    for t in tile_ids:
        gts = []
        for c, cx, cy, poly in read_labels(Path(args.labels) / f"{t}.txt", args.tile_px):
            n_gt_cls[c] = n_gt_cls.get(c, 0) + 1
            cls = c if (c != 2 or args.uncertain_as_positive) else -1
            gts.append((cls, cx, cy, poly))
        gts_by_tile[t] = gts

    def core_px(t):
        # the core in pixel coordinates of tile t: x from 0 to (core_xmax - xmin) / res,
        # y from (ymax - core_ymax) / res to the bottom (pixel rows grow southwards)
        r = plan[t]
        xmin, ymax = float(r["xmin"]), float(r["ymax"])
        return ((0.0, (float(r["core_xmax"]) - xmin) / args.res),
                ((ymax - float(r["core_ymax"])) / args.res, args.tile_px))

    def evaluate(th):
        # all TP/FP/FN/IGN events of the set with detections at score >= th
        events = []
        for t in tile_ids:
            dets = [d for d in by_tile.get(t, []) if d[0] >= th]
            for kind, item in match_tile(dets, gts_by_tile[t], radius, core_px(t)):
                events.append((kind, t, item))
        return events

    sweep = []
    for th in np.round(np.arange(0.05, 0.96, 0.05), 2):
        ev = evaluate(th)
        tp, fp, fn = (sum(e[0] == k for e in ev) for k in ("TP", "FP", "FN"))
        pr, rc, f1 = prf(tp, fp, fn)
        sweep.append({"threshold": float(th), "TP": tp, "FP": fp, "FN": fn,
                      "precision": pr, "recall": rc, "f1": f1,
                      "n_pred": tp + fp, "n_true": tp + fn,
                      "count_ratio": (tp + fp) / (tp + fn) if tp + fn else float("nan")})
    valid = [s for s in sweep if not np.isnan(s["f1"])]
    best = max(valid, key=lambda s: s["f1"]) if valid else sweep[0]
    th = args.threshold if args.threshold is not None else best["threshold"]
    log.info("tiles %d | labelled courts by class %s | uncertain %s",
             len(tile_ids), n_gt_cls, "positive" if args.uncertain_as_positive else "ignored")
    log.info("best F1 %.3f at threshold %.2f (P %.3f, R %.3f, TP %d FP %d FN %d)",
             best["f1"], best["threshold"], best["precision"], best["recall"],
             best["TP"], best["FP"], best["FN"])

    events = evaluate(th)
    with open(out / "per_tile.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tile_id", "TP", "FP", "FN"])
        for t in tile_ids:
            w.writerow([t] + [sum(e[0] == k and e[1] == t for e in events)
                              for k in ("TP", "FP", "FN")])
    save_crops(events, Path(args.images or f"data/annotation/{args.set}/images"),
               out / "errors", args.res)

    (out / "metrics.json").write_text(json.dumps({
        "pred": args.pred, "labels": args.labels, "set": args.set,
        "n_tiles": len(tile_ids), "labelled_by_class": n_gt_cls,
        "filters": {k: getattr(args, k) for k in
                    ("min_area", "max_area", "min_aspect", "max_aspect", "in_city")},
        "match_m": args.match_m, "uncertain_as_positive": args.uncertain_as_positive,
        "best_f1": best, "chosen_threshold": th, "sweep": sweep}, indent=2))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 4.5), dpi=120)
    ax.plot([s["recall"] for s in sweep], [s["precision"] for s in sweep], marker="o", ms=3)
    for s in sweep[::3]:
        ax.annotate(f'{s["threshold"]:.2f}', (s["recall"], s["precision"]), fontsize=7)
    ax.set_xlabel("recall")
    ax.set_ylabel("precision")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    ax.set_title(f"{Path(args.pred).stem} on {args.set} (match {args.match_m:g} m)")
    fig.tight_layout()
    fig.savefig(out / "pr_curve.png")
    log.info("wrote %s", out)


if __name__ == "__main__":
    main()
