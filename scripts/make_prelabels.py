"""Merge model detections and OSM boxes into pre-labels for the annotator.

Pre-labels only save time: the annotator still reviews every tile and fixes
them to the guidelines. Two weak sources, complementary:
  - model (pretrained YOLO-OBB): boxes fit the playing lines well, but recall
    is low (misses many courts);
  - OSM polygons: find courts the model misses, but boxes are loose (often the
    whole fenced area or several courts in one polygon) and some are outdated.
Merge rule: keep every model box with score >= --min-score; add an OSM box only
if no kept model box has its centre inside it or within --merge-m metres of its
centre (the model box is the better-fitting one; OSM often draws ONE polygon
around a group of courts, which must not come back as an extra box).
Everything is written as class 0; flags (multiuso, uncertain) are decided by
the annotator.

NOT for the audit set: pre-labels there would anchor the annotator and inflate
the measured recall (see docs/pipeline.md, step 4).

Example:
  python3 scripts/predict_obb.py --weights offline/models/yolo11m-obb.pt \\
      --images data/annotation/train/images --out runs/prelabel/train.csv
  python3 scripts/make_prelabels.py --set train --pred runs/prelabel/train.csv
  -> data/annotation/train/labels_pre/<tile_id>.txt
"""

import argparse
import csv
import logging
from pathlib import Path

import numpy as np
from shapely.geometry import Point, Polygon

log = logging.getLogger("prelabels")


def main():
    """Merge the zero-shot model boxes (score >= --min-score) with the OSM boxes
    that no detection covers, one YOLO-OBB file per tile in <set>/labels_pre/."""
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--set", required=True, choices=["dev", "train"])
    p.add_argument("--pred", required=True, help="CSV from predict_obb.py on this set")
    p.add_argument("--root", default="data/annotation")
    p.add_argument("--min-score", type=float, default=0.25)
    p.add_argument("--merge-m", type=float, default=10.0)
    p.add_argument("--res", type=float, default=0.3)
    p.add_argument("--tile-px", type=int, default=1024)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    root = Path(args.root) / args.set
    out = root / "labels_pre"
    out.mkdir(parents=True, exist_ok=True)
    preds = {}
    with open(args.pred) as f:
        for r in csv.DictReader(f):
            if float(r["score"]) >= args.min_score:
                poly = np.array([float(v) for v in r["poly_px"].split()]) / args.tile_px
                preds.setdefault(r["tile_id"], []).append(np.clip(poly, 0, 1))

    n_model = n_osm = n_tiles = 0
    radius = args.merge_m / args.res / args.tile_px  # in normalised units
    for img in sorted((root / "images").glob("*.jpg")):
        tid = img.stem
        lines, centres = [], []
        for poly in preds.get(tid, []):
            lines.append("0 " + " ".join(f"{v:.6f}" for v in poly))
            centres.append((poly[0::2].mean(), poly[1::2].mean()))
            n_model += 1
        osm_file = root / "labels_osm" / f"{tid}.txt"
        if osm_file.exists():
            for line in osm_file.read_text().split("\n"):
                v = line.split()
                if len(v) != 9:
                    continue
                pts = np.array([float(a) for a in v[1:]])
                c = (pts[0::2].mean(), pts[1::2].mean())
                rect = Polygon(list(zip(pts[0::2], pts[1::2])))
                if all((c[0] - a) ** 2 + (c[1] - b) ** 2 > radius ** 2
                       and not rect.contains(Point(a, b)) for a, b in centres):
                    lines.append("0 " + " ".join(v[1:]))
                    n_osm += 1
        (out / f"{tid}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        n_tiles += 1
    log.info("%d tiles -> %s | boxes: %d from the model (score >= %.2f), %d from OSM only",
             n_tiles, out, n_model, args.min_score, n_osm)


if __name__ == "__main__":
    main()
