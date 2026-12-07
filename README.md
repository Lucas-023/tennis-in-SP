# How many outdoor tennis courts are there in São Paulo?

**English** | [Português](README.pt.md)

**Answer: about 1,486 outdoor tennis courts (95 % CI 1,320–1,706)** in the
municipality of São Paulo, as seen on the 2017 aerial orthophotos of the city.
Conservative range: **1,124–1,724** (before the audit disagreements were
re-examined; see [report §6](docs/report.md#6-estimate)).

| Definition of "tennis court" | Estimate | 95 % CI |
|---|---|---|
| **Main:** tennis-only courts + multisport courts with tennis lines + uncertain | **1,486** | 1,320–1,706 |
| Without the uncertain ones | 1,432 | 1,297–1,616 |
| Strict: tennis-only courts | 1,217 | 1,038–1,352 |

An exact count is not observable from imagery (covered courts, trees, shadows,
ambiguous multisport courts), so the answer is a **statistical estimate with a
confidence interval**. A fine-tuned oriented-box detector counts courts on
every urban tile of the city, and a random, manually audited sample of tiles
corrects the detector's misses and false alarms.

**Try it in one command** (no GPU, no download, ~15 s): `python3 scripts/demo.py`
(see the [Demo guide](#demo-guide)).

- Full write-up, decisions, results and limitations: [`docs/report.md`](docs/report.md) (PT: [`docs/pt/report.md`](docs/pt/report.md))
- Technical pipeline, stage by stage: [`docs/pipeline.md`](docs/pipeline.md) (PT: [`docs/pt/pipeline.md`](docs/pt/pipeline.md))
- What counts as a court: [`docs/annotation_guidelines.md`](docs/annotation_guidelines.md) (PT: [`docs/pt/annotation_guidelines.md`](docs/pt/annotation_guidelines.md))
- Interactive map of the 1,348 counted detections: [`docs/courts_map.html`](docs/courts_map.html) (open in a browser)

![map](docs/img/courts_map.png)

---

## Overview

1. **Grid.** The municipality (IBGE boundary, 1,521 km²) is cut into 22,182
   tiles of 1024 × 1024 px at 0.3 m/px (307 m), with 40 m overlap and a
   non-overlapping *core* per tile so no court is counted twice.
2. **Strata.** Urban tiles (16,147) are all processed; rural tiles are randomly
   sampled (20 % of those with buildings, 10 % of empty forest/reservoir tiles).
3. **Imagery.** GeoSampa orthophotos (Prefeitura de São Paulo), 2017 survey,
   downloaded through the public WMS (16,833 tiles).
4. **Labels.** 760 tiles labelled by hand with a purpose-built tool:
   a **random audit** set (360 tiles, never used for training or tuning), a
   **dev** set (100) and a **train** set (300). Doubtful courts were resolved on
   the 2020 orthophoto at 10 cm.
5. **Detector.** YOLO11m-OBB pretrained on DOTA (which has a *tennis court*
   class), fine-tuned on the train set. Dev F1 0.76 → **0.92**.
6. **Count.** The model runs on all tiles: 1,348 detections at the threshold
   chosen on dev.
7. **Estimate.** Per-stratum *difference estimator* (model count + mean
   per-tile error measured on the audit) with a stratified bootstrap CI.
8. **Checks.** 200 random detections reviewed by hand: 199 courts + 1
   uncertain, 0 false positives (precision ≥ 0.98). So at least ~1,320 real
   courts are among the detections, with no recall assumption.

## Architecture

```mermaid
flowchart LR
    subgraph Laptop [laptop: has internet]
      A[geo_common.py<br/>boundary, grid] --> B[build_tile_plan.py<br/>strata, samples]
      B --> C[download_orthophotos.py<br/>GeoSampa WMS]
      C --> D[make_annotation_sets.py<br/>audit / dev / train]
      D --> E[annotate.py<br/>labelling tool]
    end
    subgraph VM [VM: V100, no internet]
      F[train_obb.py<br/>fine-tune YOLO-OBB] --> G[predict_obb.py<br/>all tiles → geo CSV]
    end
    E --> F
    G --> H[evaluate_detections.py<br/>P/R/F1, error crops]
    G --> I[estimate_count.py<br/>difference estimator + bootstrap]
    G --> J[check_detections.py<br/>precision check]
    I --> K[make_map.py<br/>maps]
    L[demo.py<br/>one-command demo] -.-> I & J & K
```

One script per stage; each one reads the previous stage's files, writes its
outputs and a log, and can be re-run or resumed on its own.

| Script | What it does |
|---|---|
| `scripts/demo.py` | **one-command demo**: estimate, precision check and maps from the shipped files; `--detect` also runs the checkpoint on the dev tiles |
| `scripts/geo_common.py` | CRS (EPSG:31983), IBGE boundary, tile grid |
| `scripts/build_tile_plan.py` | tile plan: strata (urban / rural with buildings / rural empty), random samples, OSM reference |
| `scripts/download_orthophotos.py` | resumable WMS download (georeferenced JPEG + world file); survives network drops |
| `scripts/make_annotation_sets.py` | draws the audit / dev / train sets from the plan (fixed seed) |
| `scripts/make_prelabels.py` | pre-labels for dev/train from OSM + the zero-shot model |
| `scripts/annotate.py` | labelling tool (points for the audit, 2-click oriented boxes for dev/train, 2017/2020 toggle) |
| `scripts/fetch_offline_assets.py` | weights and fonts for the offline VM |
| `scripts/train_obb.py` | fine-tuning (DOTA head reused, nadir augmentation) |
| `scripts/predict_obb.py` | inference → CSV with UTM centre, size, core / city flags |
| `scripts/evaluate_detections.py` | counting-oriented evaluation (centres within 5 m, core only), threshold sweep, FP/FN crops |
| `scripts/estimate_count.py` | difference / ratio / expansion estimators, stratified bootstrap, report tables, GeoJSON |
| `scripts/simulate_estimator.py` | validates the estimators on synthetic cities |
| `scripts/check_detections.py` | reviews a random sample of city detections (precision check) |
| `scripts/make_map.py` | static and interactive maps |

## How to run

### Setup

```
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

- Python ≥ 3.10 (tested with 3.10 on the GPU machine and 3.13 on the laptop).
- No API keys or environment variables. All data sources (GeoSampa, IBGE,
  OpenStreetMap) are public and need no login.
- For a GPU, install the PyTorch build that matches your CUDA driver
  ([pytorch.org](https://pytorch.org/get-started/locally/)) before the
  requirements. Training and city-wide inference used one V100.
- Run every command from the repository root.

### Dependencies

All in [`requirements.txt`](requirements.txt); versions are the ones the
results were produced with.

| Package | Used for | Used by | Tested |
|---|---|---|---|
| `numpy` | arrays, estimators, bootstrap | most scripts | 2.3 |
| `requests` | GeoSampa WMS/WFS, OSM Overpass, IBGE boundary | `download_orthophotos`, `build_tile_plan`, `geo_common` | 2.32 |
| `shapely` ≥ 2.0 | tile grid, point-in-polygon, box geometry | `geo_common`, `build_tile_plan`, `predict_obb`, `annotate`, ... | 2.2 |
| `pyproj` | UTM 23S (EPSG:31983) ↔ WGS84 | `geo_common`, `estimate_count`, `make_map` | 3.8 |
| `pillow` | tiles, stitching WMS pieces, error crops | `download_orthophotos`, `evaluate_detections`, `annotate` | 11.3 |
| `matplotlib` | plots, maps, labelling and review windows | `evaluate_detections`, `make_map`, `annotate`, `check_detections` | 3.10 |
| `ultralytics` 8.4.226 | YOLO11-OBB training and inference | `train_obb`, `predict_obb`, `fetch_offline_assets` | 8.4.226 |
| `torch`, `torchvision` | deep learning backend (installed by ultralytics) | `train_obb`, `predict_obb` | 2.5.1 / 0.20.1 (GPU machine) |
| `polars` | training-curve plots inside ultralytics | `train_obb` | 1.33 |

- **Interactive tools** (`annotate.py`, `check_detections.py`) open a
  matplotlib window with the Tk backend: on Linux install the system package
  `python3-tk` (e.g. `sudo apt install python3-tk`). Everything else runs
  headless.
- **What each entry point needs:** the demo (A) uses only `numpy`, `pyproj`,
  `pillow` and `matplotlib`; the model (B) adds `ultralytics`, a
  CUDA PyTorch and `polars`; the full pipeline (C) adds `requests` and internet
  access.
- **Offline GPU machine:** the wheels in `offline/wheels/` are installed with
  `pip install --no-index --no-deps offline/wheels/*.whl` on a machine that
  already has PyTorch, NumPy and OpenCV.

### Three entry points

| | What it reproduces | Needs | Time |
|---|---|---|---|
| **A. Demo** | the estimate, the precision check and the maps, from the shipped city-wide predictions | nothing | ~15 s |
| **B. Model** | baseline, fine-tuning and dev evaluation, from the labelled tiles shipped in `data/annotation/` | GPU | ~25 min |
| **C. Full pipeline** | everything, from the tile plan to the maps | internet, GPU, a human for labelling | ~10 h download + labelling |

**A. Demo**

```
python3 scripts/demo.py                       # estimate + precision check + maps
python3 scripts/demo.py --detect --device 0   # + checkpoint on the 100 dev tiles (GPU)
```

**B. Model (GPU, no download)**

```
# zero-shot baseline (DOTA weights)
python3 scripts/predict_obb.py --weights offline/models/yolo11m-obb.pt \
    --images data/annotation/dev/images --out runs/baseline/yolo11m_dev.csv
python3 scripts/evaluate_detections.py --pred runs/baseline/yolo11m_dev.csv \
    --labels data/annotation/dev/labels --set dev --out runs/baseline/eval_m_dev
# fine-tuning (a new --name keeps the shipped checkpoint models/y11m_1024_best.pt)
python3 scripts/train_obb.py --weights offline/models/yolo11m-obb.pt \
    --name y11m_repro --imgsz 1024 --epochs 100 --batch 8 --device 0
python3 scripts/predict_obb.py --weights models/y11m_repro_best.pt \
    --images data/annotation/dev/images --out runs/finetuned/y11m_repro_dev.csv
python3 scripts/evaluate_detections.py --pred runs/finetuned/y11m_repro_dev.csv \
    --labels data/annotation/dev/labels --set dev --out runs/finetuned/eval_repro_dev
```

**C. Full pipeline**

Each step is resumable; outputs and logs go to `data/` and `runs/`. Step 4 is
**manual by design**: the audit labels are the ground truth of the estimate, so
a person draws them. The labels used for the reported result are shipped, so
step 4 can be skipped.

```
# 1-3. plan and imagery (~10 h of download on a slow link; resumable)
python3 scripts/build_tile_plan.py
python3 scripts/download_orthophotos.py --plan data/tile_plan/tiles.csv --year 2017

# 4. labelling sets and labels (manual; skip to use the shipped labels)
python3 scripts/make_annotation_sets.py
for s in train dev; do                                         # pre-labels: OSM + zero-shot model
  python3 scripts/predict_obb.py --weights offline/models/yolo11m-obb.pt \
      --images data/annotation/$s/images --out runs/prelabel/$s.csv
  python3 scripts/make_prelabels.py --set $s --pred runs/prelabel/$s.csv
done
python3 scripts/annotate.py --set audit                       # no pre-labels, no model
python3 scripts/download_orthophotos.py --plan data/tile_plan/tiles.csv --year 2020 \
    --res 0.1 --tile-px 3072 --out data/orthophotos_2020_10cm --only-set audit
python3 scripts/annotate.py --set audit --alt-images data/orthophotos_2020_10cm/tiles \
    --init-from labels --out-dir labels_reviewed
python3 scripts/annotate.py --set train --alt-images data/orthophotos_2020_10cm/tiles
python3 scripts/annotate.py --set dev   --alt-images data/orthophotos_2020_10cm/tiles

# 5-6. baseline and fine-tuning (GPU): as in entry point B

# 7. city-wide inference (GPU, ~13 min on a V100)
python3 scripts/predict_obb.py --weights models/y11m_1024_best.pt \
    --images data/orthophotos_2017/tiles --out runs/city/y11m_city.csv

# 8. evaluation on the audit, estimate, checks, maps
python3 scripts/evaluate_detections.py --pred runs/city/y11m_city.csv \
    --labels data/annotation/audit/labels_adjudicated --set audit --threshold 0.70 \
    --images data/orthophotos_2017/tiles --out runs/city/eval_m_audit_adjudicated
python3 scripts/estimate_count.py --pred runs/city/y11m_city.csv \
    --labels data/annotation/audit/labels_adjudicated --threshold 0.70 \
    --out runs/city/estimate_adjudicated
python3 scripts/check_detections.py --pred runs/city/y11m_city.csv --threshold 0.70 --report
python3 scripts/make_map.py --estimate-dir runs/city/estimate_adjudicated
python3 scripts/simulate_estimator.py --reps 40 --out runs/simulation
```

The GPU machine used here had no internet: `fetch_offline_assets.py` and the
wheels in `offline/` are copied with `rsync` and installed with
`pip install --no-index --no-deps offline/wheels/*.whl`
(details in [`docs/pipeline.md`](docs/pipeline.md#3-imagery-download)).

### Adapting to other inputs

- **Another year:** `download_orthophotos.py --year 2020` downloads the 2020
  survey; steps 7–8 then give a 2020 count (the audit should be re-labelled on
  the new imagery).
- **Another threshold or label version:** `--threshold` and `--labels` of
  `estimate_count.py`; no GPU run is needed, since predictions are stored at
  score ≥ 0.05.
- **Another city:** needs its boundary (`data/boundary/`) and an orthophoto WMS.
  The rural/urban strata use São Paulo layers (Master Plan zones and the
  building layer of GeoSampa) and would have to be replaced.

## Demo guide

```
python3 scripts/demo.py
```

It runs three steps of the real pipeline on the shipped files and writes
everything to `runs/demo/`, without touching the shipped results:

1. `estimate_count.py`: difference estimator and bootstrap CI, from the 1,348
   city-wide detections and the 360 audit tiles;
2. `check_detections.py --report`: the 200 hand-reviewed detections;
3. `make_map.py`: `runs/demo/courts_map.png` and `runs/demo/courts_map.html`.

Expected end of the output:

```
================================================================
Outdoor tennis courts in São Paulo (2017): 1,486 (95% CI 1,320-1,706)
  expected (docs/report.md):         1,486 (95% CI 1,320-1,706)
Outputs: runs/demo/ (estimate/estimate.md, courts_map.html, ...)
================================================================
```

With `--detect --device 0` it also runs the released checkpoint on the 100 dev
tiles and prints its F1 (0.923 in the report). On CPU this step is very slow.

### Where to look

| Question | Evidence |
|---|---|
| What is the number and how sure are we? | `runs/city/estimate_adjudicated/estimate.md`, `estimate.json`, `estimate.log`; before adjudication: `runs/city/estimate_reviewed/` |
| Where are the courts? | `docs/courts_map.html`, `docs/img/courts_map.png` |
| How good is the detector? | dev: `runs/baseline/eval_*_dev`, `runs/finetuned/eval_*_dev` (metrics.json, pr_curve.png, errors/); audit: `runs/city/eval_m_audit_*` |
| How was it trained? | `runs/train/y11m_1024/` (args.yaml, results.csv, curves, `train_summary.json`), `runs/y11m_1024.log` |
| How did the city-wide run go? | `runs/city/y11m_city.log`, `runs/city_predict.log` |
| Are the counted detections real courts? | `data/annotation/detection_check.csv` (200 reviewed detections), `runs/city/detection_check_report.txt` |
| Is the estimator unbiased? | `docs/pipeline.md` §8 (simulation table; regenerate with `simulate_estimator.py`) |
| How much labelling went in? | `data/annotation/*/annotate_log.csv` (seconds per tile) |
| How were the tiles chosen? | `data/tile_plan/` (tiles.csv, summary.json, plan_map.png, plan.log), `data/annotation/sets.csv`, `make_sets.log` |

## Repository layout

```
README.md            this file (Portuguese: README.pt.md)
requirements.txt
docs/                report.md, pipeline.md, annotation_guidelines.md (pt/: Portuguese), maps, figures
scripts/             the pipeline (one script per stage) and demo.py
models/              y11m_1024_best.pt (chosen), y11s_1024_best.pt
runs/                predictions, evaluations, training runs, estimates, logs
data/                boundary, references, tile plan, annotation sets (images + labels)
                     (city-wide orthophotos are re-downloadable and not shipped)
offline/             weights, fonts and wheels for the offline GPU machine
```
