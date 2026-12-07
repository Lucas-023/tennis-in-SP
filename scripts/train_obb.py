"""Fine-tune a DOTA-pretrained YOLO-OBB model on São Paulo tennis courts.

Data: tiles of the train set (fit) and dev set (validation / checkpoint
selection), labelled to docs/annotation_guidelines.md, final labels in
data/annotation/<set>/labels/<tile_id>.txt (YOLO-OBB). The audit set is never
touched here.

Choices and why:
  - Start from DOTA weights: the zero-shot test showed precise boxes but low
    recall, so the features are right and need adapting to São Paulo (clay and
    green courts, 2017 orthophoto colours, shadows of towers).
  - Keep the DOTA head (default): labels are written as DOTA class 4
    ("tennis court") instead of a new class 0. The tennis-court classification
    weights are then reused instead of re-initialised, which matters with a few
    hundred labelled tiles. --new-head trains a fresh single-class head instead.
  - All three label classes (tennis_court, _multiuso, _uncertain) are positives:
    by the guidelines they are all courts; the flags only matter for reporting.
  - Only tiles that HAVE a label file are used. An unlabelled tile is not the
    same as an empty one: treating it as background would teach the model to
    ignore real courts. Save an empty .txt for reviewed tiles without courts.
  - Augmentation for nadir imagery: any rotation (degrees=180) and both flips,
    since "up" has no meaning from above; mild scale jitter (courts have a fixed
    size at a fixed GSD); mosaic, closed for the last epochs.
  - V100: AMP fp16 (no bf16 on Volta). Fixed seed, deterministic.

Offline (VM): fonts are copied from offline/fonts/ to the Ultralytics config dir
before training, so plotting never tries to download them.

Example (VM):
  python3 scripts/train_obb.py --weights offline/models/yolo11m-obb.pt \\
      --name y11m_1024 --imgsz 1024 --epochs 100 --batch 8
"""

import argparse
import csv
import json
import logging
import shutil
import time
from pathlib import Path

log = logging.getLogger("train")
CLASS_NAMES = ["tennis_court", "tennis_court_multiuso", "tennis_court_uncertain"]


def build_dataset(root: Path, sets: dict, out: Path, target_cls: int):
    """Symlink images and rewrite labels (all classes -> target_cls).
    Returns per-split counts."""
    stats = {}
    for split, set_name in sets.items():
        img_out, lab_out = out / "images" / split, out / "labels" / split
        for d in (img_out, lab_out):
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True)
        n_img = n_box = n_empty = n_unlabelled = 0
        per_cls = {c: 0 for c in CLASS_NAMES}
        for img in sorted((root / set_name / "images").glob("*.jpg")):
            lab = root / set_name / "labels" / f"{img.stem}.txt"
            if not lab.exists():
                n_unlabelled += 1
                continue
            lines = []
            for line in lab.read_text().split("\n"):
                v = line.split()
                if len(v) != 9:
                    continue
                per_cls[CLASS_NAMES[int(v[0])]] += 1
                lines.append(" ".join([str(target_cls)] + v[1:]))
            (img_out / img.name).symlink_to(img.resolve())
            (lab_out / lab.name).write_text("\n".join(lines) + ("\n" if lines else ""))
            n_img += 1
            n_box += len(lines)
            n_empty += not lines
        stats[split] = {"set": set_name, "tiles": n_img, "courts": n_box,
                        "empty_tiles": n_empty, "unlabelled_skipped": n_unlabelled,
                        "courts_by_label": per_cls}
        log.info("%s (%s): %d tiles (%d empty), %d courts %s, %d unlabelled skipped",
                 split, set_name, n_img, n_empty, n_box, per_cls, n_unlabelled)
    return stats


def main():
    """Build the dataset (symlinked images, labels rewritten to the tennis class),
    fine-tune with the settings in the module docstring, copy best.pt to
    models/<name>_best.pt and write train_summary.json."""
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", required=True, help="DOTA-pretrained OBB weights")
    p.add_argument("--name", required=True, help="run name, e.g. y11m_1024")
    p.add_argument("--root", default="data/annotation")
    p.add_argument("--train-set", default="train")
    p.add_argument("--val-set", default="dev")
    p.add_argument("--project", default="runs/train")
    p.add_argument("--imgsz", type=int, default=1024)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--patience", type=int, default=25)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr0", type=float, default=0.002)
    p.add_argument("--device", default="0")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--new-head", action="store_true",
                   help="fresh single-class head instead of reusing DOTA's")
    p.add_argument("--min-train-tiles", type=int, default=50)
    args = p.parse_args()

    run_dir = Path(args.project) / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(),
                                  logging.FileHandler(run_dir / "train_obb.log")])

    from ultralytics import YOLO, settings
    from ultralytics.utils import USER_CONFIG_DIR

    settings.update({"sync": False})  # no telemetry calls (the VM is offline)
    for font in Path("offline/fonts").glob("*.ttf"):
        dst = Path(USER_CONFIG_DIR) / font.name
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(font, dst)
            log.info("font %s -> %s", font.name, dst)

    model = YOLO(args.weights)
    if args.new_head:
        names, target = {0: "tennis_court"}, 0
    else:
        names = dict(model.names)
        target = next(i for i, n in names.items() if "tennis" in n.lower())
    log.info("weights %s | head: %s | labels written as class %d (%s)", args.weights,
             "new single-class" if args.new_head else "DOTA (reused)", target, names[target])

    ds_dir = Path("runs/datasets") / args.name
    stats = build_dataset(Path(args.root), {"train": args.train_set, "val": args.val_set},
                          ds_dir, target)
    if stats["train"]["tiles"] < args.min_train_tiles:
        raise SystemExit(f"only {stats['train']['tiles']} labelled train tiles "
                         f"(< {args.min_train_tiles}); label more or lower --min-train-tiles")
    data_yaml = ds_dir / "data.yaml"
    data_yaml.write_text(
        f"path: {ds_dir.resolve()}\ntrain: images/train\nval: images/val\nnames:\n"
        + "".join(f"  {i}: {n}\n" for i, n in names.items()))

    t0 = time.time()
    model.train(
        data=str(data_yaml), imgsz=args.imgsz, epochs=args.epochs, patience=args.patience,
        batch=args.batch, device=args.device, workers=args.workers, seed=args.seed,
        deterministic=True, amp=True, optimizer="AdamW", lr0=args.lr0, cos_lr=True,
        degrees=180.0, fliplr=0.5, flipud=0.5, scale=0.25, translate=0.1,
        mosaic=1.0, close_mosaic=10, project=str(Path(args.project).resolve()),
        name=args.name, exist_ok=True, plots=True, verbose=True,
    )

    best = run_dir / "weights" / "best.pt"
    final = {}
    results_csv = run_dir / "results.csv"
    if results_csv.exists():
        rows = list(csv.DictReader(open(results_csv)))
        key = next((k for k in rows[0] if "mAP50(B)" in k and "95" not in k), None)
        if key:
            best_row = max(rows, key=lambda r: float(r[key]))
            final = {k.strip(): float(v) for k, v in best_row.items()}
    if best.exists():
        Path("models").mkdir(exist_ok=True)
        shutil.copy2(best, Path("models") / f"{args.name}_best.pt")
    (run_dir / "train_summary.json").write_text(json.dumps({
        "args": vars(args), "dataset": stats, "names": names, "target_class": target,
        "best_epoch_metrics": final, "train_minutes": round((time.time() - t0) / 60, 1),
        "best_weights": str(Path("models") / f"{args.name}_best.pt")}, indent=2))
    log.info("done in %.1f min; best weights -> models/%s_best.pt; summary in %s",
             (time.time() - t0) / 60, args.name, run_dir / "train_summary.json")


if __name__ == "__main__":
    main()
