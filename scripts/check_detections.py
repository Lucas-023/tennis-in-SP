"""Precision check: review a random sample of the city-wide detections.

Why: the audit (300 random urban tiles) holds only ~10 courts, so the
precision and recall measured there rest on 9 detections and are very noisy.
Here a simple random sample of the detections that the estimate counts
(score >= threshold, centre in the tile core, inside the city) is reviewed one
by one. The share of true courts in the sample estimates the model's
precision on the real city, with a binomial confidence interval, and gives an
independent cross-check of the main estimate:
    true courts among the detections  ~ D * precision      (a lower bound)
    total                              ~ D * precision / recall
(recall taken from the dev set; reported for comparison, not as the main
estimate).

Each detection is shown as a crop of the 2017 tile centred on it, with the
predicted box. Answers are saved after every key press, so the review can stop
(q) and resume at any time; the same seed always draws the same sample.

Keys
  1  tennis court             2  multiuso (tennis lines + other sports)
  3  uncertain                0 / x  not a tennis court (false positive)
  d  duplicate (another detection already covers this court; false positive)
  z  wider / closer crop      e  contrast stretch
  b, <-  previous             q  quit (answers so far are saved)

Example (local, after copying the city predictions from the VM):
  python3 scripts/check_detections.py --pred runs/city/y11m_city.csv --threshold 0.70
  python3 scripts/check_detections.py --pred runs/city/y11m_city.csv --threshold 0.70 --report
"""

import argparse
import csv
import math
import random
from pathlib import Path

import numpy as np
from PIL import Image

ANSWERS = {"1": "tennis", "2": "multiuso", "3": "uncertain", "0": "no", "x": "no",
           "d": "duplicate"}
RES = 0.3                      # m per pixel of the 2017 tiles
CROPS_M = (90.0, 220.0)        # crop sizes (metres) toggled with z


def load_population(pred: Path, threshold: float):
    """The detections the estimate counts: same filters as estimate_count.py
    (score >= threshold, centre in a tile core, inside the city), sorted so the
    seeded sample is reproducible."""
    with open(pred) as f:
        rows = [r for r in csv.DictReader(f)
                if float(r["score"]) >= threshold and r["in_core"] == "1"
                and r["in_city"] == "1"]
    rows.sort(key=lambda r: (r["tile_id"], float(r["cx_px"]), float(r["cy_px"])))
    return rows


def det_key(r):
    """Stable id of a detection (tile + pixel centre), the key of the answers CSV."""
    return f'{r["tile_id"]}:{float(r["cx_px"]):.1f}:{float(r["cy_px"]):.1f}'


def wilson(k: int, n: int, z: float = 1.96):
    """Wilson score interval for a proportion k/n. Unlike the normal
    approximation it stays inside [0, 1] and is valid at k = n (200/200)."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def read_answers(path: Path):
    """Answers saved so far: det_key -> row."""
    if not path.exists():
        return {}
    with open(path) as f:
        return {r["key"]: r for r in csv.DictReader(f)}


def write_answers(path: Path, answers: dict):
    """Save all answers atomically (tmp file + rename) after every key press."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["key", "tile_id", "cx_px", "cy_px", "score",
                                          "x_utm", "y_utm", "answer"])
        w.writeheader()
        w.writerows(answers.values())
    tmp.replace(path)


def report(answers: dict, D: int, recall: float):
    """Print the answer counts and, per court definition, the precision P with
    its Wilson CI, D * P (true courts among the D detections, needs no recall)
    and D * P / R (total, with R the dev recall)."""
    vals = [a["answer"] for a in answers.values()]
    n = len(vals)
    print(f"\nreviewed {n} detections (population D = {D})")
    for k in ("tennis", "multiuso", "uncertain", "no", "duplicate"):
        print(f"  {k:10s} {vals.count(k):4d}")
    defs = {"main (tennis+multiuso+uncertain)": {"tennis", "multiuso", "uncertain"},
            "no_uncertain (tennis+multiuso)": {"tennis", "multiuso"},
            "strict (tennis only)": {"tennis"}}
    print(f"\n{'definition':34s} {'precision':>9s} {'95% CI':>15s} {'D*P':>6s} "
          f"{'D*P/R':>7s} (R = dev recall {recall:.3f})")
    for name, ok in defs.items():
        k = sum(v in ok for v in vals)
        lo, hi = wilson(k, n)
        p = k / n if n else float("nan")
        print(f"{name:34s} {p:9.3f} {lo:7.3f}-{hi:6.3f} {D * p:6.0f} {D * p / recall:7.0f}"
              f"   (CI of D*P/R: {D * lo / recall:.0f}-{D * hi / recall:.0f})")


class Reviewer:
    """Matplotlib window showing one sampled detection at a time: a crop of the
    2017 tile centred on it, with the predicted box in yellow. A key records the
    answer, saves the CSV and moves to the next detection."""

    def __init__(self, plt, sample, images: Path, answers: dict, out: Path):
        self.plt, self.sample, self.images = plt, sample, images
        self.answers, self.out = answers, out
        self.crop_i, self.contrast = 0, False
        self.idx = next((i for i, r in enumerate(sample) if det_key(r) not in answers),
                        len(sample) - 1)
        self.fig, self.ax = plt.subplots(figsize=(8, 8.4))
        self.fig.subplots_adjust(left=0.01, right=0.99, top=0.92, bottom=0.05)
        self.fig.text(0.01, 0.01, "1 tennis | 2 multiuso | 3 uncertain | 0/x not a court | "
                      "d duplicate | z zoom | e contrast | b back | q quit", fontsize=8)
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.cache = {}
        self.show()

    def tile(self, tid):
        """Tile image as an array (only the last tile is kept in memory)."""
        if tid not in self.cache:
            self.cache = {tid: np.asarray(Image.open(self.images / f"{tid}.jpg").convert("RGB"))}
        return self.cache[tid]

    def show(self):
        """Draw the current detection: 90 m or 220 m crop (z), contrast (e)."""
        r = self.sample[self.idx]
        img = self.tile(r["tile_id"])
        h, w = img.shape[:2]
        cx, cy = float(r["cx_px"]), float(r["cy_px"])
        half = CROPS_M[self.crop_i] / RES / 2
        x0, x1 = int(max(0, cx - half)), int(min(w, cx + half))
        y0, y1 = int(max(0, cy - half)), int(min(h, cy + half))
        crop = img[y0:y1, x0:x1].astype(float)
        if self.contrast:
            lo, hi = np.percentile(crop, (2, 98))
            crop = np.clip((crop - lo) / max(hi - lo, 1), 0, 1)
        else:
            crop = crop / 255
        self.ax.clear()
        self.ax.imshow(crop, extent=(x0 - 0.5, x1 - 0.5, y1 - 0.5, y0 - 0.5))
        poly = np.array(r["poly_px"].split(), float).reshape(-1, 2)
        closed = np.vstack([poly, poly[:1]])
        self.ax.plot(closed[:, 0], closed[:, 1], "-", color="yellow", lw=1.2, alpha=0.8)
        self.ax.set_xticks([])
        self.ax.set_yticks([])
        prev = self.answers.get(det_key(r), {}).get("answer", "-")
        done = len(self.answers)
        self.ax.set_title(f"{self.idx + 1}/{len(self.sample)}  tile {r['tile_id']}  "
                          f"score {float(r['score']):.2f}  | answer: {prev}  | "
                          f"reviewed {done}/{len(self.sample)}", fontsize=9)
        self.fig.canvas.draw_idle()

    def on_key(self, ev):
        """Answer keys (1/2/3/0/x/d) save and advance; b goes back, z/e change
        the view, q quits."""
        k = ev.key
        r = self.sample[self.idx]
        if k in ANSWERS:
            self.answers[det_key(r)] = {
                "key": det_key(r), "tile_id": r["tile_id"], "cx_px": r["cx_px"],
                "cy_px": r["cy_px"], "score": r["score"], "x_utm": r["x_utm"],
                "y_utm": r["y_utm"], "answer": ANSWERS[k]}
            write_answers(self.out, self.answers)
            if self.idx + 1 < len(self.sample):
                self.idx += 1
            else:
                self.ax.set_title("all detections reviewed - press q", fontsize=10)
                self.fig.canvas.draw_idle()
                return
        elif k in ("b", "left"):
            self.idx = max(0, self.idx - 1)
        elif k == "z":
            self.crop_i = 1 - self.crop_i
        elif k == "e":
            self.contrast = not self.contrast
        elif k == "q":
            self.plt.close(self.fig)
            return
        else:
            return
        self.show()


def main():
    """Draw the seeded sample from the counted detections, open the review
    window (unless --report), then print the precision report."""
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pred", required=True, help="city-wide CSV from predict_obb.py")
    p.add_argument("--threshold", type=float, required=True, help="the one used in the estimate")
    p.add_argument("--images", default="data/orthophotos_2017/tiles")
    # same population and seed every run: the review can stop and resume
    p.add_argument("--n", type=int, default=200, help="sample size")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="data/annotation/detection_check.csv")
    p.add_argument("--dev-recall", type=float, default=108 / 115,
                   help="recall of the chosen model on dev at this threshold (TP 108 / 115)")
    p.add_argument("--report", action="store_true", help="only print the results")
    args = p.parse_args()

    pop = load_population(Path(args.pred), args.threshold)
    sample = random.Random(args.seed).sample(pop, min(args.n, len(pop)))
    out = Path(args.out)
    answers = read_answers(out)
    print(f"population D = {len(pop)} detections; sample {len(sample)} (seed {args.seed}); "
          f"already reviewed {sum(det_key(r) in answers for r in sample)}")
    if not args.report:
        import matplotlib
        matplotlib.use("TkAgg")
        import matplotlib.pyplot as plt
        for k in list(plt.rcParams):
            if k.startswith("keymap."):
                plt.rcParams[k] = []
        plt.rcParams["toolbar"] = "None"
        reviewer = Reviewer(plt, sample, Path(args.images), answers, out)  # keep a reference: matplotlib holds callbacks weakly
        plt.show()
        del reviewer
    keys = {det_key(r) for r in sample}
    report({k: v for k, v in read_answers(out).items() if k in keys}, len(pop), args.dev_recall)


if __name__ == "__main__":
    main()
