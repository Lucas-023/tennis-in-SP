"""Run a YOLO-OBB model on orthophoto tiles and write geo-referenced detections.

One script for both uses:
  - baseline: Ultralytics weights pretrained on DOTA v1 (which has a "tennis
    court" class), zero-shot, on the audit/dev tiles;
  - final run: the chosen (possibly fine-tuned) model on all downloaded tiles.

Design choices:
  - Predict ONCE at a low confidence (default 0.05) and store everything;
    thresholds and geometric filters are applied later (evaluate_detections.py,
    estimation). Changing a threshold then never needs a new GPU run.
  - Only the tennis-court class is kept (found by name in model.names, so it
    works for DOTA weights and for our fine-tuned single-class model).
  - Each detection is converted to UTM (EPSG:31983) from the tile bbox in the
    plan, and tagged with:
        in_core: centre inside the tile's core (de-duplicates the 40 m overlap:
                 a court is counted only in the tile whose core holds it);
        in_city: centre inside the municipality boundary;
        length_m, width_m, area_m2, aspect: for the geometric filters.
  - Resumable: tiles already in the output CSV are skipped.

Example (on the VM):
  python3 scripts/predict_obb.py --weights models/yolo11m-obb.pt \\
      --images data/annotation/dev/images --out runs/baseline/yolo11m_dev.csv
"""

import argparse
import csv
import logging
import math
import time
from pathlib import Path

import shapely
from shapely.geometry import Point

from geo_common import load_boundary

FIELDS = ["tile_id", "score", "cls_name", "cx_px", "cy_px", "w_px", "h_px",
          "angle_rad", "poly_px", "x_utm", "y_utm", "length_m", "width_m",
          "area_m2", "aspect", "in_core", "in_city"]
log = logging.getLogger("predict")


def load_plan(path: Path):
    """tile_id -> bbox and core bbox in UTM metres, from the tile plan CSV.
    The core is the non-overlapping part of the tile (its lower-left
    267.2 x 267.2 m): a detection is counted only in the tile whose core holds
    its centre, which removes the duplicates created by the 40 m overlap."""
    with open(path) as f:
        return {r["tile_id"]: {k: float(r[k]) for k in
                               ("xmin", "ymin", "xmax", "ymax", "core_xmax", "core_ymax")}
                for r in csv.DictReader(f)}


def tennis_class_ids(names: dict, pattern: str):
    """Class ids whose name contains `pattern` (e.g. 'tennis' -> DOTA class 4).
    Other classes (plane, ship, basketball court...) are dropped."""
    ids = [i for i, n in names.items() if pattern.lower() in n.lower()]
    if not ids:
        raise SystemExit(f"no class matching '{pattern}' in model.names: {names}")
    return set(ids)


def detections_for_tile(result, tile, res, keep_ids, names, city):
    """Turn one Ultralytics OBB result into CSV rows, one per tennis detection.

    For each oriented box (centre cx, cy, width w, height h, rotation r in
    pixels) it computes:
      - the UTM centre: x = xmin + cx * res, y = ymax - cy * res (image rows
        grow downwards, northing grows upwards; res = 0.3 m/px);
      - length and width in metres (the longer side is the length), area and
        aspect ratio, kept for optional geometric filters;
      - in_core: centre inside the tile's core (the counting rule);
      - in_city: centre inside the municipality polygon.
    Nothing is filtered here except the class: thresholds and flags are
    applied later, so tuning never needs a new GPU run."""
    obb = result.obb
    if obb is None or len(obb) == 0:
        return []
    # float64: with float32 a UTM northing (~7.4e6 m) keeps only ~0.5 m precision.
    xywhr = obb.xywhr.cpu().numpy().astype("float64")
    polys = obb.xyxyxyxy.cpu().numpy().astype("float64")
    confs = obb.conf.cpu().numpy().astype("float64")
    clss = obb.cls.cpu().numpy().astype(int)
    rows = []
    for (cx, cy, w, h, r), poly, conf, c in zip(xywhr, polys, confs, clss):
        if c not in keep_ids:
            continue
        x = tile["xmin"] + cx * res
        y = tile["ymax"] - cy * res
        length, width = max(w, h) * res, min(w, h) * res
        rows.append({
            "tile_id": result.tile_id, "score": round(float(conf), 4),
            "cls_name": names[c],
            "cx_px": round(float(cx), 1), "cy_px": round(float(cy), 1),
            "w_px": round(float(w), 1), "h_px": round(float(h), 1),
            "angle_rad": round(float(r), 4),
            "poly_px": " ".join(f"{v:.1f}" for v in poly.reshape(-1)),
            "x_utm": round(x, 2), "y_utm": round(y, 2),
            "length_m": round(length, 2), "width_m": round(width, 2),
            "area_m2": round(length * width, 1),
            "aspect": round(length / width, 3) if width > 0 else math.inf,
            "in_core": int(tile["xmin"] <= x < tile["core_xmax"]
                           and tile["ymin"] <= y < tile["core_ymax"]),
            "in_city": int(city.contains(Point(x, y))),
        })
    return rows


def main():
    """Run the model over a folder of tiles in batches and append the detections
    to one CSV. Resumable: every processed tile id (with or without detections)
    is written to <out>.done, and tiles already listed there are skipped."""
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", required=True, help="e.g. models/yolo11m-obb.pt")
    p.add_argument("--images", required=True, help="folder with <tile_id>.jpg")
    p.add_argument("--out", required=True, help="output CSV")
    p.add_argument("--plan", default="data/tile_plan/tiles.csv")
    p.add_argument("--res", type=float, default=0.3)
    p.add_argument("--class-name", default="tennis",
                   help="substring identifying the tennis class in model.names")
    p.add_argument("--conf", type=float, default=0.05)
    p.add_argument("--iou", type=float, default=0.5, help="NMS IoU inside a tile")
    p.add_argument("--imgsz", type=int, default=1024)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default="0", help="'0' for the first GPU, 'cpu'")
    p.add_argument("--half", action="store_true", help="fp16 inference (GPU)")
    p.add_argument("--limit", type=int, help="process at most N tiles (smoke test)")
    args = p.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(),
                                  logging.FileHandler(out.with_suffix(".log"))])

    from ultralytics import YOLO  # imported late so --help works without it

    plan = load_plan(Path(args.plan))
    city = load_boundary()
    shapely.prepare(city)
    paths = sorted(Path(args.images).glob("*.jpg"))
    done_file = out.with_suffix(".done")  # tiles processed, incl. those with 0 detections
    done = set(done_file.read_text().split()) if done_file.exists() else set()
    todo = [p_ for p_ in paths if p_.stem not in done and p_.stem in plan]
    if args.limit:
        todo = todo[:args.limit]
    log.info("%d tiles in %s, %d already done, %d to process", len(paths), args.images,
             len(done), len(todo))

    model = YOLO(args.weights)
    keep = tennis_class_ids(model.names, args.class_name)
    shown = {i: model.names[i] for i in sorted(keep)[:5]}
    log.info("weights %s | kept %d class(es) %s%s | conf>=%.2f imgsz %d fp16=%s",
             args.weights, len(keep), shown, " ..." if len(keep) > 5 else "",
             args.conf, args.imgsz, args.half)

    new_file = not out.exists()
    t0, n_det = time.time(), 0
    with open(out, "a", newline="") as f, open(done_file, "a") as fd:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        for k in range(0, len(todo), args.batch):
            chunk = todo[k:k + args.batch]
            results = model.predict([str(c) for c in chunk], imgsz=args.imgsz,
                                    conf=args.conf, iou=args.iou, device=args.device,
                                    quantize="fp16" if args.half else None, verbose=False)
            # write the rows and mark the tiles done after each batch, so an
            # interruption loses at most one batch
            for path, r in zip(chunk, results):
                r.tile_id = path.stem
                rows = detections_for_tile(r, plan[path.stem], args.res, keep,
                                           model.names, city)
                w.writerows(rows)
                n_det += len(rows)
                fd.write(path.stem + "\n")
            f.flush()
            fd.flush()
            n = min(k + args.batch, len(todo))
            rate = n / (time.time() - t0)
            if n % (args.batch * 10) == 0 or n == len(todo):
                log.info("%d/%d tiles, %d detections (%.1f tiles/s)", n, len(todo), n_det, rate)
    log.info("done: %d new detections -> %s", n_det, out)


if __name__ == "__main__":
    main()
