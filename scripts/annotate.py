"""Minimal labelling tool for the tennis-court tiles (matplotlib, no install).

Two modes, because the sets need different things:
  - points (default for --set audit): click the CENTRE of each court. The
    audit is only used for counting (centre matching within 5 m, core-only),
    so a box would cost time and add nothing. A fixed-size, axis-aligned
    23.8 x 11 m box is written around the click so every set shares the
    YOLO-OBB format; only its centre is meaningful.
  - boxes (default for dev/train): two clicks per court, at the middle of the
    two BASELINES (the ends of the long axis, on the outer lines). Length and
    angle come from the clicks; the width is length * 10.97/23.77 (fixed court
    proportions), so a third click is never needed. Pre-labels are shown and
    edited: labels_pre/ (model + OSM) if present, else labels_osm/.
    The audit never shows pre-labels (they would anchor the annotator).

Label the WHOLE tile, not only the core (the dashed square): a court just
outside the core still matters, because a detection inside the core near the
border would otherwise be scored as a false positive.

Saving: moving to another tile (Enter / n / p) saves the current one, also
when it has no court (empty .txt = "reviewed, no court"). A missing file means
"not reviewed yet"; the tool starts at the first unreviewed tile, so it can be
stopped (q) and resumed at any time. q does NOT save the tile on screen.

Every saved tile is appended to <set>/annotate_log.csv (seconds spent, number
of courts) to report labelling effort.

Second imagery (--alt-images): show another image of the same tile, e.g. the
2020 orthophoto at 10 cm, and switch between the two with t. The tiles share
the footprint (307.2 m), so labels are in the same normalised coordinates
whatever the image resolution. Used to resolve doubtful courts of the audit:
  python3 scripts/annotate.py --set audit --alt-images data/orthophotos_2020_10cm/tiles \
      --init-from labels --out-dir labels_reviewed [--only-class 2]
--init-from starts each tile from the first-pass labels; the reviewed labels go
to a new folder, so the first pass is kept and the two can be compared.

Agreement check (for the report): re-label a random 10 % of the reviewed tiles
blind into another folder, then compare the two folders with
evaluate-style centre matching:
  python3 scripts/annotate.py --set audit --sample 0.1 --out-dir labels_recheck

Controls
  left click     points: add court | boxes: 1st and 2nd baseline click
  right click    delete the court under / nearest to the mouse (also: x, Delete)
  1 / 2 / 3      class tennis_court / multiuso / uncertain; with the mouse over
                 a court, changes that court's class
  Enter, n, ->   save and go to next tile
  p, <-          save and go to previous tile
  u              undo last added court
  Esc            cancel a half-drawn box
  r              boxes mode: discard edits and reload the pre-labels
  e              toggle contrast stretch (helps in shadows)
  t              switch main / alternative image (--alt-images)
  scroll, + / -  zoom in/out at the mouse; 0 resets the view. Zooming out
                 past the tile shows a grey margin: for a court cut by the
                 border, click its hidden baseline there (box is clipped)
  h              print this help
  q              quit (current tile NOT saved)

Examples:
  python3 scripts/annotate.py --set audit
  python3 scripts/annotate.py --set train
  python3 scripts/annotate.py --set dev --start 123_456
"""

import argparse
import csv
import math
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image

CLASSES = ["tennis_court", "tennis_court_multiuso", "tennis_court_uncertain"]
COLORS = ["lime", "cyan", "orange"]
TILE_M = 307.2                  # tile footprint (m): 1024 px at 0.3 m
COURT_L, COURT_W = 23.77, 10.97  # doubles court, outer lines (m)
STRIDE_M = 267.2                # tile stride = core size (m), see build_tile_plan.py
PICK_PX = 30                    # how close the mouse must be to pick a court
EDGE_MARGIN = 0.15   # zoom-out margin around the tile, fraction of the tile


# ----------------------------------------------------------------- geometry / io
def box_from_axis(p0, p1):
    """4x2 polygon from the two baseline midpoints; None if the clicks coincide."""
    (x0, y0), (x1, y1) = p0, p1
    length = math.hypot(x1 - x0, y1 - y0)
    if length < 3:
        return None
    ux, uy = (x1 - x0) / length, (y1 - y0) / length
    nx, ny = -uy, ux
    h = length * COURT_W / COURT_L / 2
    return np.array([[x0 + nx * h, y0 + ny * h], [x1 + nx * h, y1 + ny * h],
                     [x1 - nx * h, y1 - ny * h], [x0 - nx * h, y0 - ny * h]])


def box_at_centre(cx, cy, res):
    """Fixed 23.8 x 11 m axis-aligned box around one click (audit 'points'
    mode: only the centre matters for counting, the box keeps one label format)."""
    hl, hw = COURT_L / res / 2, COURT_W / res / 2
    return np.array([[cx - hl, cy - hw], [cx + hl, cy - hw],
                     [cx + hl, cy + hw], [cx - hl, cy + hw]])


def read_labels(path: Path, w: int, h: int):
    """[[cls, 4x2 corners in pixels]] from a YOLO-OBB file (normalised coords)."""
    items = []
    if path.exists():
        for line in path.read_text().split("\n"):
            v = line.split()
            if len(v) != 9:
                continue
            pts = np.array([float(a) for a in v[1:]]).reshape(4, 2) * [w, h]
            items.append([int(v[0]), pts])
    return items


def clip_to_tile(pts, w: int, h: int):
    """Box partly outside the tile -> the rotated rectangle around its visible
    part (YOLO convention for objects cut by the border). Clipping each corner
    on its own would give a skewed quadrilateral instead of a rectangle."""
    if pts.min() >= 0 and (pts[:, 0] <= w).all() and (pts[:, 1] <= h).all():
        return pts
    from shapely.geometry import Polygon, box
    vis = Polygon(pts).intersection(box(0, 0, w, h))
    if vis.is_empty or vis.area < 1:
        return None
    return np.asarray(vis.oriented_envelope.exterior.coords)[:4]


def write_labels(path: Path, items, w: int, h: int):
    """Write YOLO-OBB labels (class + 4 normalised corners), clipping boxes to
    the tile. Atomic (tmp file + rename): a crash never leaves half a file.
    An empty file means 'reviewed, no court'."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for cls, pts in items:
        pts = clip_to_tile(np.asarray(pts, float), w, h)
        if pts is None:
            continue
        n = np.clip(pts / [w, h], 0, 1).reshape(-1)
        lines.append(f"{cls} " + " ".join(f"{v:.6f}" for v in n))
    tmp = path.with_suffix(".tmp")
    tmp.write_text("\n".join(lines) + ("\n" if lines else ""))
    tmp.replace(path)


def contains(pts, x, y):
    """Point-in-convex-quad test."""
    sign = None
    for k in range(4):
        (ax, ay), (bx, by) = pts[k], pts[(k + 1) % 4]
        c = (bx - ax) * (y - ay) - (by - ay) * (x - ax)
        if c != 0:
            if sign is None:
                sign = c > 0
            elif (c > 0) != sign:
                return False
    return True


# ----------------------------------------------------------------- the tool
class Annotator:
    """One matplotlib window that walks through the tiles of a set.

    State: the current tile (idx), its labels (items = [[cls, 4x2 pixels]]),
    the class used for new labels (cur_cls) and, in 'boxes' mode, the first
    click of a box waiting for the second (pending). Mouse and keyboard
    callbacks edit the items; leaving a tile (Enter/n/p) saves its labels and
    logs the time spent. Labels are always drawn on the 2017 pixel grid, so
    switching to the 2020 image (t) never moves them."""

    def __init__(self, plt, set_dir: Path, tiles, out_dir: Path, mode: str, log_path: Path,
                 alt_dir: Path | None = None, init_from: str | None = None):
        self.plt, self.set_dir, self.tiles = plt, set_dir, tiles
        self.alt_dir, self.init_from, self.show_alt = alt_dir, init_from, alt_dir is not None
        self.out_dir, self.mode, self.log_path = out_dir, mode, log_path
        self.idx, self.cur_cls, self.items = 0, 0, []
        self.pending, self.mouse, self.enhance = None, None, False
        self.fig, self.ax = plt.subplots(figsize=(10, 10))
        self.fig.subplots_adjust(left=0.01, right=0.99, top=0.95, bottom=0.04)
        self.fig.text(0.01, 0.01, "click: add | right/x: delete | 1-3: class | Enter/n: save+next"
                      " | p: prev | u: undo | e: contrast | t: other image | +/-: zoom, 0: reset | q: quit",
                      fontsize=8)
        self.img_artist, self.overlays, self.preview = None, [], None
        for ev, fn in (("button_press_event", self.on_click), ("key_press_event", self.on_key),
                       ("motion_notify_event", self.on_move), ("scroll_event", self.on_scroll)):
            self.fig.canvas.mpl_connect(ev, fn)

    # -- tiles
    def label_path(self, tile):
        return self.out_dir / f"{tile}.txt"

    def load(self, idx):
        """Open tile idx: images, its labels (initial_items), the core outline
        (dashed white), the tile border (red) and the grey margin around it."""
        self.idx = max(0, min(idx, len(self.tiles) - 1))
        tile = self.tiles[self.idx]
        self.main = np.asarray(Image.open(self.set_dir / "images" / f"{tile}.jpg").convert("RGB"))
        self.h, self.w = self.main.shape[:2]
        self.res = TILE_M / self.w
        alt = self.alt_dir / f"{tile}.jpg" if self.alt_dir else None
        self.alt = (np.asarray(Image.open(alt).convert("RGB"))
                    if alt is not None and alt.exists() else None)
        self.items, self.source = self.initial_items(tile)
        self.pending, self.t0 = None, time.time()
        self.ax.clear()
        self.ax.set_facecolor("0.35")   # grey margin outside the tile (clear() resets it)
        # Both images drawn on the main image's pixel grid, so labels never move.
        self.img_artist = self.ax.imshow(self.shown_image(),
                                         extent=(-0.5, self.w - 0.5, self.h - 0.5, -0.5))
        core = STRIDE_M / self.res   # core = lower-left stride x stride square of the tile
        self.ax.plot([0, core, core], [self.h - core, self.h - core, self.h], "--",
                     color="white", lw=0.8, alpha=0.6)
        # Tile border (red) and the grey margin are always visible, so a court
        # cut by the border can be finished by clicking in the margin.
        self.ax.plot([0, self.w, self.w, 0, 0], [0, 0, self.h, self.h, 0], "-",
                     color="red", lw=1)
        self.full_view()
        self.ax.set_xticks([])
        self.ax.set_yticks([])
        self.overlays, self.preview = [], None
        self.redraw()

    def initial_items(self, tile):
        """Labels to start from, in priority order: this tile's own saved labels,
        then --init-from (e.g. the first audit pass when reviewing), then the
        pre-labels (boxes mode only). Returns (items, source name)."""
        own = self.label_path(tile)
        if own.exists():
            return read_labels(own, self.w, self.h), "saved"
        if self.init_from:
            p = self.set_dir / self.init_from / f"{tile}.txt"
            if p.exists():
                return read_labels(p, self.w, self.h), self.init_from
        if self.mode == "boxes":
            for d in ("labels_pre", "labels_osm"):
                p = self.set_dir / d / f"{tile}.txt"
                if p.exists():
                    return read_labels(p, self.w, self.h), d
        return [], "new"

    def which_image(self):
        if self.alt_dir is None:
            return "main"
        if self.alt is None:
            return "main (alt image not downloaded)"
        return "ALT" if self.show_alt else "main"

    def shown_image(self):
        """The 2017 or the alternative image, optionally contrast-stretched (e)."""
        raw = self.alt if (self.show_alt and self.alt is not None) else self.main
        if not self.enhance:
            return raw
        img = raw.astype(np.float32)
        lo, hi = np.percentile(img[::4, ::4], (2, 98))
        return (np.clip((img - lo) / max(hi - lo, 1), 0, 1) * 255).astype(np.uint8)

    def save(self):
        """Write this tile's labels and append one row to annotate_log.csv
        (tile, courts, seconds spent): the source of the labelling-time figures."""
        tile = self.tiles[self.idx]
        write_labels(self.label_path(tile), self.items, self.w, self.h)
        new = not self.log_path.exists()
        with open(self.log_path, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["tile_id", "out_dir", "mode", "courts", "seconds", "time"])
            w.writerow([tile, self.out_dir.name, self.mode, len(self.items),
                        round(time.time() - self.t0, 1), time.strftime("%Y-%m-%d %H:%M:%S")])

    def n_done(self):
        return sum(self.label_path(t).exists() for t in self.tiles)

    # -- drawing
    def redraw(self):
        """Redraw the labels (circles in points mode, boxes otherwise, coloured
        by class), the pending first click, and the status line in the title."""
        for a in self.overlays:
            a.remove()
        self.overlays = []
        for cls, pts in self.items:
            c = COLORS[cls]
            if self.mode == "points":
                cx, cy = pts.mean(0)
                self.overlays += self.ax.plot(cx, cy, "o", ms=14, mfc="none", mec=c, mew=2)
                self.overlays += self.ax.plot(cx, cy, "+", ms=8, color=c, mew=1.5)
            else:
                closed = np.vstack([pts, pts[:1]])
                self.overlays += self.ax.plot(closed[:, 0], closed[:, 1], "-", color=c, lw=1.5)
                self.overlays += self.ax.plot(*pts[:2].mean(0), ".", color=c, ms=4)
        if self.pending is not None:
            self.overlays += self.ax.plot(*self.pending, "x", color="yellow", ms=10, mew=2)
        tile = self.tiles[self.idx]
        self.ax.set_title(
            f"{self.set_dir.name} [{self.mode}]  {self.idx + 1}/{len(self.tiles)}  tile {tile}"
            f"  | courts: {len(self.items)} ({self.source})  | class: {self.cur_cls + 1}="
            f"{CLASSES[self.cur_cls]}  | reviewed {self.n_done()}/{len(self.tiles)}"
            f"  | image: {self.which_image()}  | v2",
            fontsize=9, color=COLORS[self.cur_cls] if self.cur_cls else "black")
        self.fig.canvas.draw_idle()

    # -- picking
    def item_under(self, x, y):
        """Index of the label nearest to (x, y): inside its box, or within
        PICK_PX of its centre; None if there is none."""
        best, best_d = None, None
        for k, (_, pts) in enumerate(self.items):
            cx, cy = pts.mean(0)
            d = math.hypot(cx - x, cy - y)
            inside = self.mode == "boxes" and contains(pts, x, y)
            if (inside or d <= PICK_PX) and (best_d is None or d < best_d):
                best, best_d = k, d
        return best

    # -- events
    def on_click(self, ev):
        """Left click: add a point (points mode), or the 1st / 2nd baseline
        midpoint of a box (boxes mode). Right click: delete the label under it."""
        if ev.inaxes is not self.ax or ev.xdata is None:
            return
        x, y = ev.xdata, ev.ydata
        if ev.button == 3:
            self.delete_at(x, y)
        elif ev.button == 1:
            if self.mode == "points":
                self.items.append([self.cur_cls, box_at_centre(x, y, self.res)])
            elif self.pending is None:
                self.pending = (x, y)
            else:
                pts = box_from_axis(self.pending, (x, y))
                self.pending = None
                self.clear_preview()
                if pts is not None:
                    self.items.append([self.cur_cls, pts])
            self.redraw()

    def delete_at(self, x, y):
        k = self.item_under(x, y)
        if k is not None:
            self.items.pop(k)
            self.redraw()

    def clear_preview(self):
        if self.preview is not None:
            self.preview.remove()
            self.preview = None

    def on_move(self, ev):
        """Track the mouse (keys act on the label under it) and, between the two
        clicks of a box, draw a dotted preview of the box."""
        if ev.inaxes is not self.ax or ev.xdata is None:
            return
        self.mouse = (ev.xdata, ev.ydata)
        if self.mode == "boxes" and self.pending is not None:
            pts = box_from_axis(self.pending, self.mouse)
            if pts is None:
                return
            closed = np.vstack([pts, pts[:1]])
            if self.preview is None:
                (self.preview,) = self.ax.plot(closed[:, 0], closed[:, 1], ":", color="yellow")
            else:
                self.preview.set_data(closed[:, 0], closed[:, 1])
            self.fig.canvas.draw_idle()

    def on_scroll(self, ev):
        if ev.inaxes is not self.ax or ev.xdata is None:
            return
        self.zoom(ev.xdata, ev.ydata, ev.button == "up")

    def zoom(self, cx, cy, zoom_in):
        """Zoom by 1.5x around (cx, cy); never wider than the tile + margin."""
        f = 1 / 1.5 if zoom_in else 1.5
        x0, x1 = self.ax.get_xlim()
        y0, y1 = self.ax.get_ylim()
        nx0, nx1 = cx + (x0 - cx) * f, cx + (x1 - cx) * f
        ny0, ny1 = cy + (y0 - cy) * f, cy + (y1 - cy) * f
        # Zooming out may go past the tile border (grey margin, up to EDGE_MARGIN
        # of the tile per side) so the hidden baseline of a court cut by the
        # border can be clicked; the saved box is clipped to the image.
        max_w = self.w * (1 + 2 * EDGE_MARGIN)
        if nx1 - nx0 >= max_w:
            self.full_view()
        else:
            self.ax.set_xlim(nx0, nx1)
            self.ax.set_ylim(ny0, ny1)
        self.fig.canvas.draw_idle()

    def full_view(self):
        m = self.w * EDGE_MARGIN
        self.ax.set_xlim(-m, self.w + m)
        self.ax.set_ylim(self.h + m, -m)

    def on_key(self, ev):
        """Keyboard commands (also listed at the bottom of the window): 1-3 class
        (and re-class the label under the mouse), Enter/n next, p previous, x
        delete, u undo, Esc cancel a box, r reload pre-labels, e contrast,
        t switch image, +/-/0 zoom, h help, q quit."""
        k = ev.key
        if k in ("1", "2", "3"):
            self.cur_cls = int(k) - 1
            if self.mouse is not None:
                j = self.item_under(*self.mouse)
                if j is not None:
                    self.items[j][0] = self.cur_cls
            self.redraw()
        elif k in ("enter", "n", "right"):
            self.save()
            if self.idx + 1 < len(self.tiles):
                self.load(self.idx + 1)
            else:
                self.redraw()
                self.ax.set_title(f"last tile saved - reviewed {self.n_done()}/{len(self.tiles)}"
                                  " - press q to quit", fontsize=10, color="red")
                self.fig.canvas.draw_idle()
        elif k in ("p", "left"):
            self.save()
            self.load(self.idx - 1)
        elif k in ("x", "delete", "backspace") and self.mouse is not None:
            self.delete_at(*self.mouse)
        elif k == "u" and self.items:
            self.items.pop()
            self.redraw()
        elif k == "escape":
            self.pending = None
            self.clear_preview()
            self.redraw()
        elif k == "r" and self.mode == "boxes":
            tile = self.tiles[self.idx]
            for d in ("labels_pre", "labels_osm"):
                p = self.set_dir / d / f"{tile}.txt"
                if p.exists():
                    self.items, self.source = read_labels(p, self.w, self.h), d
                    break
            else:
                self.items, self.source = [], "new"
            self.redraw()
        elif k in ("e", "t"):
            if k == "e":
                self.enhance = not self.enhance
            else:
                self.show_alt = not self.show_alt
            self.redraw()
            self.img_artist.set_data(self.shown_image())
            self.fig.canvas.draw_idle()
        elif k in ("+", "=", "-"):
            cx, cy = self.mouse or (self.w / 2, self.h / 2)
            self.zoom(cx, cy, k != "-")
        elif k == "0":
            self.full_view()
            self.fig.canvas.draw_idle()
        elif k == "h":
            print(__doc__)
        elif k == "q":
            self.plt.close(self.fig)


def main():
    """Pick the tiles to show (all, --tiles, --only-class, or a --sample
    re-check), open the
    first unreviewed one and start the Annotator window."""
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--set", required=True, help="audit, dev or train")
    p.add_argument("--root", default="data/annotation")
    p.add_argument("--mode", choices=["points", "boxes"],
                   help="default: points for audit, boxes otherwise")
    p.add_argument("--out-dir", default="labels",
                   help="folder inside the set for the labels (labels_recheck for the agreement check)")
    p.add_argument("--start", help="tile_id to open first (default: first unreviewed)")
    p.add_argument("--sample", type=float,
                   help="re-label only this random fraction of tiles already reviewed in labels/")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--alt-images", help="folder with another image of the same tiles "
                   "(e.g. data/orthophotos_2020_10cm/tiles); t switches")
    p.add_argument("--init-from", help="folder inside the set to start unreviewed tiles from "
                   "(e.g. labels, when reviewing into --out-dir labels_reviewed)")
    p.add_argument("--tiles", help="comma list of tile ids to open (e.g. the audit tiles "
                   "where model and labels disagree)")
    p.add_argument("--only-class", help="only tiles whose --init-from (or labels) file has "
                   "one of these classes, e.g. 2 or 0,1,2")
    args = p.parse_args()

    set_dir = Path(args.root) / args.set
    tiles = sorted(f.stem for f in (set_dir / "images").glob("*.jpg"))
    if args.tiles:
        want_t = args.tiles.split(",")
        missing = [t for t in want_t if t not in tiles]
        if missing:
            raise SystemExit(f"not in {set_dir / 'images'}: {missing}")
        tiles = want_t
    if not tiles:
        raise SystemExit(f"no images in {set_dir / 'images'} (run make_annotation_sets.py first)")
    if args.only_class:
        want = set(args.only_class.split(","))
        src = set_dir / (args.init_from or "labels")
        tiles = [t for t in tiles if (src / f"{t}.txt").exists() and want & {
            ln.split()[0] for ln in (src / f"{t}.txt").read_text().splitlines() if ln.strip()}]
        if not tiles:
            raise SystemExit(f"no tile in {src} has class {args.only_class}")
    mode = args.mode or ("points" if args.set == "audit" else "boxes")
    out_dir = set_dir / args.out_dir
    if args.sample:
        done = [t for t in tiles if (set_dir / "labels" / f"{t}.txt").exists()]
        tiles = sorted(random.Random(args.seed).sample(done, max(1, round(len(done) * args.sample))))
        print(f"agreement check: {len(tiles)} tiles -> {out_dir}")

    import matplotlib
    import matplotlib.pyplot as plt
    for key in list(matplotlib.rcParams):
        if key.startswith("keymap."):
            matplotlib.rcParams[key] = []   # free all keys (s, q, p, l, ...) for the tool
    matplotlib.rcParams["toolbar"] = "None"

    tool = Annotator(plt, set_dir, tiles, out_dir, mode, set_dir / "annotate_log.csv",
                     Path(args.alt_images) if args.alt_images else None, args.init_from)
    start = (tiles.index(args.start) if args.start in tiles else
             next((i for i, t in enumerate(tiles) if not tool.label_path(t).exists()), 0))
    tool.load(start)
    print(f"{set_dir.name}: {len(tiles)} tiles, mode {mode}, labels -> {out_dir}, "
          f"starting at {start + 1} ({tiles[start]}); press h for help")
    plt.show()
    print(f"reviewed {tool.n_done()}/{len(tiles)}")


if __name__ == "__main__":
    main()
