"""Select the tiles to annotate (audit and dev sets) and prepare them for labelling.

Why three sets:
  - audit: tiles drawn AT RANDOM from each downloaded stratum. Measures the
    detector's precision/recall without selection bias and corrects the final
    count. Never used to tune anything. No pre-labels: the annotator must look
    at every tile exhaustively, without being anchored to OSM (which misses
    courts), otherwise recall would be overestimated.
  - dev: tiles that contain OSM-mapped courts (plus some random urban tiles as
    negatives). Used to choose the model, confidence threshold and geometric
    filters. Pre-labelled from OSM polygons to save time; pre-labels are only a
    starting point and must be corrected to the guidelines.
  - train: tiles for fine-tuning, disjoint from audit and dev. Enriched with
    tiles that hold OSM courts (positives are rare: most random tiles have no
    court) plus random urban tiles (negatives and courts OSM does not know).
    Pre-labelled from OSM; model pre-labels are merged in by make_prelabels.py.

Selection is drawn from the PLAN, not from the tiles already on disk: the
download goes row by row (south to north), so picking only downloaded tiles
would bias the sample geographically. Images not downloaded yet are reported;
re-run the script later to copy them (it is idempotent).

Outputs (in --out, default data/annotation):
  sets.csv                       tile_id, set, stratum
  audit/images/*.jpg             tiles to label exhaustively
  dev/images/*.jpg               tiles to label
  dev/labels_osm/*.txt           OSM pre-labels, YOLO-OBB format
  train/images, train/labels_osm the same for the training set
  classes.txt                    label names (see docs/annotation_guidelines.md)

Example:
  python3 scripts/make_annotation_sets.py
"""

import argparse
import csv
import json
import logging
import random
import shutil
from pathlib import Path

from shapely.geometry import Polygon

from geo_common import to_utm

CLASSES = ["tennis_court", "tennis_court_multiuso", "tennis_court_uncertain"]
log = logging.getLogger("sets")


def osm_court_polygons(cache: Path):
    """OSM tennis-court ways as polygons in EPSG:31983."""
    polys = []
    for e in json.loads(cache.read_text())["elements"]:
        g = e.get("geometry") or []
        if e["type"] == "way" and len(g) >= 4:
            poly = to_utm(Polygon([(p["lon"], p["lat"]) for p in g]))
            if poly.is_valid and poly.area > 0:
                polys.append((f"way/{e['id']}", poly))
    return polys


def yolo_obb_line(poly, tile, res, px):
    """Minimum rotated rectangle of an OSM polygon, as a normalised YOLO-OBB
    line: class x1 y1 x2 y2 x3 y3 x4 y4 (pixel coords / image size)."""
    rect = poly.minimum_rotated_rectangle
    pts = list(rect.exterior.coords)[:4]
    vals = []
    for x, y in pts:
        u = (x - tile["xmin"]) / res / px
        v = (tile["ymax"] - y) / res / px
        vals += [min(max(u, 0.0), 1.0), min(max(v, 0.0), 1.0)]
    return "0 " + " ".join(f"{v:.6f}" for v in vals)


def main():
    """Draw the audit / dev / train sets once (fixed seeds) and save sets.csv;
    on later runs keep that selection and only copy newly downloaded images
    and OSM pre-labels into data/annotation/<set>/."""
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--plan", default="data/tile_plan/tiles.csv")
    p.add_argument("--osm", default="data/reference/osm_tennis_courts.json")
    p.add_argument("--tiles-dir", default="data/orthophotos_2017/tiles")
    p.add_argument("--out", default="data/annotation")
    p.add_argument("--res", type=float, default=0.3)
    p.add_argument("--tile-px", type=int, default=1024)
    p.add_argument("--audit-urban", type=int, default=300)
    p.add_argument("--audit-rural", type=int, default=30,
                   help="from the rural-with-buildings sample")
    p.add_argument("--audit-empty", type=int, default=30,
                   help="from the rural-empty sample (checks false positives "
                        "in forest/water)")
    p.add_argument("--dev-osm", type=int, default=80)
    p.add_argument("--dev-random", type=int, default=20)
    p.add_argument("--train-osm", type=int, default=200,
                   help="train tiles whose core holds an OSM court")
    p.add_argument("--train-random", type=int, default=100,
                   help="random urban train tiles")
    p.add_argument("--seed", type=int, default=2017)
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(),
                                  logging.FileHandler(out / "make_sets.log")])
    (out / "classes.txt").write_text("\n".join(CLASSES) + "\n")

    with open(args.plan) as f:
        tiles = {r["tile_id"]: {**r, **{k: float(r[k]) for k in
                 ("xmin", "ymin", "xmax", "ymax", "core_xmax", "core_ymax")}}
                 for r in csv.DictReader(f)}

    sets_file = out / "sets.csv"
    if sets_file.exists():
        # Keep an existing selection: re-running must never change the sets
        # (labels may already exist), it only copies newly downloaded images.
        with open(sets_file) as f:
            members = [(r["tile_id"], r["set"]) for r in csv.DictReader(f)]
        log.info("using existing %s (%d tiles)", sets_file, len(members))
    else:
        rng = random.Random(args.seed)
        by_status = {}
        for tid, t in tiles.items():
            by_status.setdefault(t["status"], []).append(tid)
        for v in by_status.values():
            v.sort()
        audit = (rng.sample(by_status["urban"], args.audit_urban)
                 + rng.sample(by_status["rural_sample"], args.audit_rural)
                 + rng.sample(by_status["rural_empty_sample"], args.audit_empty))
        taken = set(audit)

        # Dev: urban tiles whose core holds the centre of an OSM court.
        with open(Path(args.plan).parent / "osm_courts.csv") as f:
            osm_tiles = sorted({r["core_tile"] for r in csv.DictReader(f)
                                if r["tile_status"] == "urban" and r["core_tile"] not in taken})
        dev = rng.sample(osm_tiles, min(args.dev_osm, len(osm_tiles)))
        taken |= set(dev)
        dev += rng.sample([t for t in by_status["urban"] if t not in taken], args.dev_random)
        members = [(t, "audit") for t in audit] + [(t, "dev") for t in dev]
        with open(sets_file, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["tile_id", "set", "stratum", "status"])
            for tid, s in members:
                w.writerow([tid, s, tiles[tid]["stratum"], tiles[tid]["status"]])
        log.info("new selection: %d audit, %d dev (seed %d)", len(audit), len(dev), args.seed)

    if not any(s == "train" for _, s in members) and args.train_osm + args.train_random > 0:
        # Drawn from what audit/dev left, so the three sets never overlap.
        rng = random.Random(args.seed + 1)
        taken = {t for t, _ in members}
        with open(Path(args.plan).parent / "osm_courts.csv") as f:
            osm_tiles = sorted({r["core_tile"] for r in csv.DictReader(f)
                                if r["tile_status"] == "urban" and r["core_tile"] not in taken})
        train = rng.sample(osm_tiles, min(args.train_osm, len(osm_tiles)))
        taken |= set(train)
        urban = sorted(t for t, v in tiles.items() if v["status"] == "urban" and t not in taken)
        train += rng.sample(urban, args.train_random)
        with open(sets_file, "a", newline="") as f:
            w = csv.writer(f)
            for tid in train:
                w.writerow([tid, "train", tiles[tid]["stratum"], tiles[tid]["status"]])
        members += [(t, "train") for t in train]
        log.info("added train set: %d tiles (%d with OSM courts available, seed %d)",
                 len(train), len(osm_tiles), args.seed + 1)

    polys = osm_court_polygons(Path(args.osm))
    src = Path(args.tiles_dir)
    copied = missing = prelabelled = 0
    for tid, s in members:
        img_dir = out / s / "images"
        img_dir.mkdir(parents=True, exist_ok=True)
        dst = img_dir / f"{tid}.jpg"
        if not dst.exists():
            if (src / f"{tid}.jpg").exists():
                shutil.copy2(src / f"{tid}.jpg", dst)
                for ext in (".jgw", ".prj"):
                    if (src / f"{tid}{ext}").exists():
                        shutil.copy2(src / f"{tid}{ext}", img_dir / f"{tid}{ext}")
                copied += 1
            else:
                missing += 1
                continue
        if s in ("dev", "train"):
            lab_dir = out / s / "labels_osm"
            lab_dir.mkdir(parents=True, exist_ok=True)
            lab = lab_dir / f"{tid}.txt"
            if not lab.exists():
                t = tiles[tid]
                tile_box = Polygon([(t["xmin"], t["ymin"]), (t["xmax"], t["ymin"]),
                                    (t["xmax"], t["ymax"]), (t["xmin"], t["ymax"])])
                lines = [yolo_obb_line(pg, t, args.res, args.tile_px)
                         for _, pg in polys if tile_box.contains(pg.centroid)]
                lab.write_text("\n".join(lines) + ("\n" if lines else ""))
                prelabelled += 1

    counts = {k: sum(s == k for _, s in members) for k in ("audit", "dev", "train")}
    log.info("images copied now: %d | still not downloaded: %d | OSM pre-labels written: %d",
             copied, missing, prelabelled)
    log.info("sets %s -> %s", counts, out)
    if missing:
        log.info("run this script again after the download to copy the missing images")


if __name__ == "__main__":
    main()
