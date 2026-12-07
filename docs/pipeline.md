# Pipeline: Counting Outdoor Tennis Courts in São Paulo

**Question.** How many outdoor (uncovered) tennis courts are there in the
municipality of São Paulo?

**Answer format.** "Exact" is not attainable from imagery alone, so the
deliverable is a **point estimate with a confidence interval**, obtained by
detecting courts on aerial orthophotos and correcting the raw count with the
error measured on a randomly sampled, manually audited set of tiles.
"What counts as a court" is fixed in
[`annotation_guidelines.md`](annotation_guidelines.md).

---

## Overview

```mermaid
flowchart TD
    A[0. Prior: Fermi estimate + OSM count] --> B
    B[1. Area & grid<br/>IBGE boundary, 1024 px tiles @ 0.3 m] --> C
    C[2. Tile plan<br/>PDE rural zone + building layer<br/>strata & random samples] --> D
    D[3. Download<br/>GeoSampa 2017 orthophotos, WMS] --> E
    E[4. Annotation<br/>audit set random + dev set] --> F
    F[5. Baseline<br/>YOLO-OBB pretrained on DOTA, zero-shot] --> G
    G{Good enough?} -- no --> H[6. Fine-tune on São Paulo labels]
    H --> I
    G -- yes --> I[7. City-wide inference<br/>geo-referencing, de-dup, score threshold]
    I --> J[8. Estimation<br/>difference estimator, strata,<br/>bootstrap CI, precision check]
    J --> K[9. Deliverables<br/>maps, README, report, logs]
```

| Stage | Script | Runs on | Status |
|---|---|---|---|
| 0. Prior | `primeiropalpite.md` | — | done |
| 1. Area & grid | `scripts/geo_common.py` | laptop | done |
| 2. Tile plan | `scripts/build_tile_plan.py` | laptop | done |
| 3. Download | `scripts/download_orthophotos.py` | laptop (VM has no internet) | done (16,833 tiles 2017; 2020 at 10 cm on demand) |
| 4. Annotation | `scripts/make_annotation_sets.py` + `scripts/annotate.py` | laptop | done (audit 360, dev 100, train 300) |
| 5. Baseline | `scripts/predict_obb.py` + `scripts/evaluate_detections.py` | VM (V100) | done (dev F1 0.761) |
| 6. Fine-tune | `scripts/make_prelabels.py` + `scripts/train_obb.py` | laptop + VM | done (dev F1 0.923) |
| 7. Inference | `scripts/predict_obb.py` | VM (V100) | done (1,348 detections) |
| 8. Estimation | `scripts/estimate_count.py` (+ `simulate_estimator.py`, `check_detections.py`) | laptop | done (1,486, 95 % CI 1,320–1,706) |
| 9. Deliverables | `README.md`, `docs/report.md`, `scripts/make_map.py` | laptop | done |

Results, decisions and limitations: [`report.md`](report.md).

---

## 0. Prior (sanity check, before any experiment)

- Fermi decomposition by facility type (clubs, condominiums, houses, schools,
  parks) giving a **central value** and a plausible range.
- Verifiable anchor: **640 tennis courts are mapped in OpenStreetMap** inside the
  municipality (Overpass, 2026-12-03). OSM is known to be incomplete in Brazil,
  so the true number is expected to be well above this.
- The final CV estimate is compared against both; large disagreements must be
  explained.

## 1. Area of interest and tile grid

- **Boundary:** official IBGE polygon of the municipality (code 3550308),
  1521.2 km², reprojected to **SIRGAS 2000 / UTM 23S (EPSG:31983)**, the native
  CRS of the orthophotos (metric, so distances and areas are in metres).
- **Tiles:** 1024 × 1024 px at **0.3 m/px** = 307.2 m. A court's playing area
  (23.8 × 11 m) becomes ≈ 79 × 37 px: clearly visible, and close to the scale of
  the DOTA dataset the pretrained detector was trained on.
- **Overlap 40 m** (> 26 m, the diagonal of a playing area), so every court lies
  entirely inside at least one tile.
- **Core rule against double counting:** each tile owns a non-overlapping
  267.2 m × 267.2 m *core* (its lower-left square). Cores partition the plane;
  a court is counted only in the tile whose core contains its centre.
- Grid anchored at (0, 0) in UTM, so tile ids are identical across runs.
- Result: **22,182 tiles** touch the municipality.

## 2. Tile plan: strata and samples

Goal: spend download/compute where courts can exist, without silently dropping
anything.

- **Building flag:** a tile is "empty" if the city's official building layer
  (GeoSampa `edificacao`, ~2.8 M footprints) has no building within 100 m of it.
  Queried via WFS (`count=1`, ~1–2 s per query, cached and resumable), first by
  8 × 8 tile blocks, then per tile.
- **Evidence for 100 m:** distance from each of the 640 OSM courts to the nearest
  building: 389 touching, 213 ≤ 25 m, 28 ≤ 50 m, 7 ≤ 100 m (637/640 = 99.5 %
  within 100 m), 3 > 500 m.
- **The building layer has holes.** The 3 courts "> 500 m" were inspected on the
  orthophoto: a dense neighbourhood in the north with two clay courts and a farm
  with a court in the south, both with clearly visible buildings missing from the
  layer. Therefore "empty" is **not** used to drop tiles, only to define a
  low-prior stratum.
- **Strata** (by the tile centre and the Rural Zone of the 2014 Master Plan,
  GeoSampa `pde2014_v_zu_zr_01a_map`):

| Stratum | Tiles N | Downloaded n | Treatment |
|---|---|---|---|
| Urban zone (any building flag) | 16,147 | 16,147 | processed in full |
| Rural, with buildings | 818 | 164 (20 %) | simple random sample |
| Rural, empty (forest, reservoirs) | 5,217 | 522 (10 %) | simple random sample |
| **Total** | **22,182** | **16,833** | |

- Samples use a fixed seed (42), so the plan is reproducible.
- If no court is found in a sampled stratum, the **rule of three** bounds the
  number of tiles with courts at 3·N/n (95 %), assuming the detector would have
  found them: ≈ 30 for rural empty (0 detections in 522 tiles). It does not
  apply to rural with buildings, which had one (false) detection.
- Outputs in `data/tile_plan/`: `tiles.csv` (one row per tile: bbox, core,
  stratum, building flag, status), `osm_courts.csv`, `summary.json`,
  `plan_map.png`, `plan.log`.

## 3. Imagery download

- **Source:** GeoSampa raster WMS (Prefeitura de São Paulo), public, no login.
  Two surveys were evaluated:

| Layer | Year | Native GSD | Server speed (8 workers) | Notes |
|---|---|---|---|---|
| `ORTO_RGB_2020` | 2020 | 10 cm | ~7.5 s/tile | true orthophoto |
| `Orto_PMD_RGB_2017` | 2017 | ~10–12 cm | ~2–4 s/tile | tall buildings lean, longer shadows |

- **Decision: 2017 for the city-wide run** (≈ 10 h vs ≈ 35 h; court appearance is
  equivalent). 2020 at 10 cm was downloaded only where a human needed it to
  decide doubtful courts (audit review and 81 train/dev tiles); the 2017 → 2020
  change was not measured.
- Each tile is saved as JPEG + world file (`.jgw`) + `.prj`, so pixels map to
  UTM coordinates and tiles open directly in QGIS.
- Built for unattended runs: resumable (atomic writes, skip existing), waits out
  internet drops and server overload (HTTP 429/5xx) without giving up, retry
  passes for failed tiles, clean Ctrl+C, `manifest.csv` + `download.log`.
- The VM (V100) has no access to these services: tiles are downloaded on the
  laptop and copied with `scp`/`rsync`.

**VM setup (offline).** The VM has no internet, so everything goes from the
laptop:
1. `python3 scripts/fetch_offline_assets.py` → `offline/models/*.pt` (DOTA
   weights) and `offline/fonts/` (Ultralytics plotting fonts).
2. Wheels in `offline/wheels/`: `ultralytics`, `ultralytics-thop`,
   `nvidia-ml-py`, `polars` 1.33.1 (needed at the end of training for the
   results plots).
3. `scp -r offline data scripts ...` to the VM, then install without
   resolving dependencies (PyTorch, NumPy, OpenCV etc. are expected on the VM;
   `polars` 1.33.1 is used because its wheel works on any Python ≥ 3.9):
   `pip install --no-index --no-deps offline/wheels/*.whl`. Fonts are copied by
   `train_obb.py` itself.

## 4. Annotation

Rules: [`annotation_guidelines.md`](annotation_guidelines.md). Tool:
`scripts/annotate.py` (matplotlib, nothing to install, writes YOLO-OBB
directly, resumable, logs seconds per tile to `<set>/annotate_log.csv`).
Two modes, because the sets need different things:

- **points (audit):** one click on the centre of each court. The audit is only
  used for counting (centre matching within 5 m, core only), so drawing boxes
  would cost time and add nothing; a fixed 23.8 × 11 m box is written around
  the click to keep one label format.
- **boxes (dev, train):** two clicks on the middle of the two baselines. Length
  and angle come from the clicks, the width from the fixed court proportions
  (10.97 / 23.77), so a court takes two clicks instead of four corners.
  Pre-labels are shown and edited in place.

Labels: `0 tennis_court`, `1 tennis_court_multiuso`,
`2 tennis_court_uncertain` (`data/annotation/classes.txt`).

`scripts/make_annotation_sets.py` selects the sets from the **plan** (not from
the tiles already on disk, because the download goes south → north and would
bias the sample), with a fixed seed, and copies the images as they arrive
(idempotent: re-run after the download; an existing `sets.csv` is never
re-drawn).

| Set | Selection | Size | Used for |
|---|---|---|---|
| **Audit** | random: 300 urban + 30 rural-with-buildings + 30 rural-empty tiles | 360 tiles | final precision/recall and the count correction; **never** used for tuning. Rural tiles mainly check false positives in forest/water |
| **Dev** | 80 urban tiles whose core holds an OSM court + 20 random urban tiles | 100 tiles | thresholds, filters, model choice |
| **Train** | 200 urban tiles whose core holds an OSM court + 100 random urban tiles, disjoint from audit/dev | 300 tiles | fine-tuning (step 6) |

- The audit set is labelled **before** any model is run on it, and gets **no
  pre-labels**: anchoring the annotator to OSM (which misses many courts) would
  inflate the measured recall.
- Dev and train get **pre-labels** to save time, built by
  `scripts/make_prelabels.py` from two weak sources: the pretrained model's
  detections (score ≥ 0.25; tight boxes but low recall) and OSM polygons
  (minimum rotated rectangle; find courts the model misses but are loose, and
  OSM often draws one polygon around a group of courts). An OSM box is added
  only if it contains no model detection and none is within 10 m. Result in
  `<set>/labels_pre/`; the annotator corrects them and saves the final labels in
  `<set>/labels/`.
- **Every reviewed tile gets a label file, empty if it has no court.** Training
  uses only tiles with a label file: an unreviewed tile is not a negative.

**Annotation workflow (laptop):**

```
python3 scripts/make_annotation_sets.py            # re-run as tiles arrive
python3 scripts/predict_obb.py --weights offline/models/yolo11m-obb.pt --device cpu \
    --images data/annotation/train/images --out runs/prelabel/train.csv
python3 scripts/make_prelabels.py --set train --pred runs/prelabel/train.csv
python3 scripts/annotate.py --set audit        # first, no model, no pre-labels
# review the audit with the 2020 orthophoto at 10 cm (t switches 2017/2020)
python3 scripts/download_orthophotos.py --plan data/tile_plan/tiles.csv --year 2020 \
    --only-set audit --res 0.1 --tile-px 3072 --out data/orthophotos_2020_10cm
python3 scripts/annotate.py --set audit --alt-images data/orthophotos_2020_10cm/tiles \
    --init-from labels --out-dir labels_reviewed
python3 scripts/annotate.py --set train
python3 scripts/annotate.py --set dev
# planned, not done: blind re-label of 10 % of the audit for inter-rater agreement
# python3 scripts/annotate.py --set audit --sample 0.1 --out-dir labels_recheck
```

## 5. Baseline: pretrained YOLO-OBB, zero-shot

- Ultralytics YOLO-OBB weights pretrained on **DOTA v1**, which includes a
  *tennis court* class: a working detector with no training. Tested:
  `yolo11s-obb` and `yolo11m-obb` (downloaded by
  `scripts/fetch_offline_assets.py`); larger models were not run.
- **Why oriented boxes:** courts appear at every angle; an axis-aligned box
  around a rotated court also covers its neighbours, which breaks one-box-per-
  court counting in clubs with adjacent courts. OBB also gives length and width
  in metres.
- **Why zero-shot first:** it is the cheapest honest reference. If the
  pretrained model already reaches high precision and recall on the dev
  set, fine-tuning is not needed; if not, its error analysis says what the
  fine-tuning data must contain.
- Inference on dev + audit tiles at 1024 px (the tiles' native size, no
  resizing), keeping only the tennis-court class; sweep the confidence
  threshold.
- `scripts/predict_obb.py` runs a model **once at low confidence (0.05)** and
  stores every tennis-court detection with its UTM centre, size, aspect, and the
  `in_core` / `in_city` flags. Thresholds and filters are applied afterwards, so
  tuning never needs a new GPU run. Resumable.
- `scripts/evaluate_detections.py`: a detection matches a labelled court if the
  centres are within **5 m** (counting-oriented, greedy one-to-one by score);
  only objects whose centre is in the tile **core** are scored, i.e. the same
  rule as the final count. `uncertain` labels are an ignore region by default
  (neither TP nor FN; option to count them). Outputs a threshold sweep with
  precision, recall, F1 and predicted/true count ratio, the PR curve,
  per-tile errors and **crops of every FP and FN** for the error analysis.
- Error analysis: group FPs (padel, multisport, pools, roofs, parking) and FNs
  (shadow, trees, faded clay, tile borders) from the crops.
- Geometric filters (area, aspect) were planned but not applied: the final run
  uses the score threshold only (`estimate.json`, `filters`).

**Commands (VM):**

```
python3 scripts/predict_obb.py --weights offline/models/yolo11m-obb.pt --half \
    --images data/annotation/dev/images --out runs/baseline/yolo11m_dev.csv
python3 scripts/evaluate_detections.py --set dev --pred runs/baseline/yolo11m_dev.csv \
    --labels data/annotation/dev/labels --out runs/baseline/eval_m_dev
```

## 6. Fine-tuning

`scripts/train_obb.py` (VM). Why each choice:

- **Start from DOTA weights:** zero-shot boxes are precise but recall is low,
  so the features are right and need adapting to São Paulo (clay and green
  courts, 2017 colours, tower shadows).
- **Reuse the DOTA head:** labels are written as DOTA class 4 ("tennis court")
  instead of a new class, so the tennis-court classification weights are kept
  rather than re-initialised; this matters with a few hundred labelled tiles.
  `--new-head` is the ablation.
- **All three label classes are positives** (they are all courts by the
  guidelines); flags only matter for reporting.
- **Augmentation for nadir imagery:** any rotation (`degrees=180`) and both
  flips, because "up" means nothing from above; mild scale jitter (±25 %),
  since courts have a fixed size at a fixed GSD; mosaic, closed for the last 10
  epochs.
- **Hard negatives come for free:** padel, basketball and futsal courts in the
  train tiles are unlabelled background.
- **Validation = dev set** (checkpoint selection, early stopping, patience 25);
  the audit set is never seen.
- AdamW, lr0 0.002 with cosine decay (gentle: fine-tuning, not training from
  scratch); V100 AMP fp16 (no bf16 on Volta); fixed seed, deterministic.
- **Compared on dev:** `yolo11s` vs `yolo11m`, both at 1024 px; `yolo11m` was
  chosen (dev F1 0.923). A 1536 px input and the `--new-head` ablation were not
  run.
- **Caveat:** train and dev tiles are disjoint but neighbouring tiles overlap;
  17 of the 115 scored dev courts also appear in a train image, so dev metrics
  are optimistic (see [`report.md`](report.md) §4).
- Output: Ultralytics run (`results.csv`, curves, batches), `train_summary.json`
  (dataset counts per label, best-epoch metrics, time) and
  `models/<name>_best.pt`.

```
python3 scripts/train_obb.py --weights offline/models/yolo11m-obb.pt \
    --name y11m_1024 --imgsz 1024 --epochs 100 --batch 8
python3 scripts/predict_obb.py --weights models/y11m_1024_best.pt --half \
    --images data/annotation/dev/images --out runs/finetuned/y11m_dev.csv
python3 scripts/evaluate_detections.py --set dev --pred runs/finetuned/y11m_dev.csv \
    --labels data/annotation/dev/labels --out runs/finetuned/eval_m_dev
```

## 7. City-wide inference and post-processing

1. Run the chosen model on all 16,833 downloaded tiles.
2. Pixel → UTM using each tile's world file.
3. Keep a detection only if its centre is in the tile's **core** (removes
   duplicates from the 40 m overlap) and inside the municipality polygon.
4. Score threshold 0.70 (chosen on dev). Geometric filters were planned but not
   applied.
5. Output: `runs/city/y11m_city.csv` (one row per detection: UTM centre, OBB,
   score, size, tile, core / city flags); `estimate_count.py` writes the counted
   detections as GeoJSON for the map.

## 8. Estimation and uncertainty

`scripts/estimate_count.py`. Per stratum s: N_s tiles in the city, n_s
processed, D_s filtered detections in processed tile cores; on the audit tiles
of the stratum, x_i = predicted and y_i = true courts per tile core.

- **Main: difference estimator, per stratum**
  total_s = N_s × ( D_s / n_s + mean over audit tiles of (y_i − x_i) ),
  i.e. the model's count per tile plus the average correction per tile measured
  where the truth is known. Design-unbiased for any detector (relative to the
  audit labels), with the variance
  of the residuals y − x (small when the model tracks the truth).
- **Secondary: ratio estimator**, the intuitive "precision / recall"
  correction: c_s = Σy / Σx = (TP+FN)/(TP+FP) = precision/recall,
  total_s = N_s × D_s / n_s × c_s. Biased upwards with rare, clustered courts
  (E[1/X] > 1/E[X]).
- **Check: expansion estimator**, model-free: total_s = N_s × mean(y_i).
  Unbiased but much noisier.
- **Each stratum uses its own audit tiles.** In forest/water almost every
  detection is a false positive; correcting them with the city's
  precision/recall multiplies them instead of removing them.
- **Confidence interval:** stratified bootstrap (2000 replicates) resampling
  tiles, not courts, because courts cluster in clubs: audit tiles within each
  stratum and the processed sample tiles of the rural strata.
- **Definitions (sensitivity):** main = tennis_court + multiuso + uncertain (as
  in the guidelines); no_uncertain; strict (tennis_court only).
- **2017 → 2020 (planned, not done):** label the audit tiles again on 2020
  imagery; change factor f = Σ true 2020 / Σ true 2017 (bootstrapped jointly),
  2020 estimate = 2017 estimate × f.
- Outputs: `estimate.json`, `estimate.md` (report tables), `audit_tiles.csv`,
  `detections.geojson` (for the map).

**Validated by simulation before use** (`scripts/simulate_estimator.py`):
synthetic cities on the real tile plan and audit design, clustered courts
(negative binomial), a detector with 60 % recall and 0.04 false positives per
tile, 40 cities:

| Estimator | Mean relative error (s.e.) | SD | 95 % CI coverage | Mean CI width |
|---|---|---|---|---|
| **difference** | **+1.7 % (1.4 %)** | 8.7 % | **0.97** | **41 %** |
| ratio | +4.7 % (1.5 %) | 9.7 % | 0.95 | 44 % |
| expansion | −0.5 % (2.4 %) | 14.9 % | 0.97 | 61 % |

The first version (ratio estimator with a pooled correction for the rural
strata) was **+11 % biased**, with 90 % coverage: the simulation found it, which
is how the per-stratum difference estimator was chosen.

**Limits of this simulation.** The synthetic city is denser than the real one
(~0.25 vs ~0.09 courts per urban tile, so ~75 instead of ~11 audit courts), the
detector's errors do not depend on clubs, and 40 replicates give coverage to
±0.03. It validates the bias, not the CI coverage in the real sparse setting.

```
python3 scripts/estimate_count.py --pred runs/city/y11m_city.csv \
    --labels data/annotation/audit/labels_adjudicated --threshold 0.70 \
    --out runs/city/estimate_adjudicated
python3 scripts/simulate_estimator.py --reps 40 --out runs/simulation
```

## 9. Deliverables

- Static and interactive maps of the counted detections (`scripts/make_map.py`:
  `docs/img/courts_map.png`, Leaflet `docs/courts_map.html`). Counts per
  subprefecture were not done.
- `README.md` following the challenge guidelines: overview, architecture, how to
  run (quick demo and the full pipeline as a sequence of commands), demo guide.
- `docs/report.md`: results, decisions, limitations.
- Logs, configs, plots and the model checkpoints (`models/`, `runs/`).

---

## Known limitations

The full list, including the audit's size and the dev leakage, is in
[`report.md`](report.md) §7.

- **Imagery date:** 2017; the city has changed since.
- **Covered courts:** invisible from above by construction; translucent covers
  and air domes are excluded by rule, not detected.
- **Building layer holes:** measured with OSM courts; handled by sampling instead
  of exclusion.
- **OSM as a weak label:** incomplete and sometimes outdated (courts that no
  longer exist, facilities built after 2017); never used as ground truth.
- **2017 leaning buildings:** tall towers lean and cast long shadows over nearby
  ground, which can hide courts in dense high-rise areas.

## Repository layout

```
cloudwalk2/
├── README.md
├── README.pt.md                     # Portuguese
├── requirements.txt
├── docs/
│   ├── report.md                    # results, decisions, limitations
│   ├── pipeline.md                  # this file
│   ├── courts_map.html              # interactive map
│   ├── annotation_guidelines.md
│   ├── pt/                          # Portuguese versions (report, pipeline, guidelines)
│   └── img/
├── scripts/
│   ├── demo.py                      # one-command demo (estimate, check, maps)
│   ├── geo_common.py                # CRS, boundary, grid
│   ├── build_tile_plan.py           # strata and samples
│   ├── download_orthophotos.py      # resilient WMS download
│   ├── make_annotation_sets.py      # audit / dev selection, OSM pre-labels
│   ├── fetch_offline_assets.py      # weights + fonts for the offline VM
│   ├── predict_obb.py               # YOLO-OBB inference → geo-referenced CSV
│   ├── evaluate_detections.py       # P/R/F1 sweep, PR curve, FP/FN crops
│   ├── make_prelabels.py            # model + OSM pre-labels for annotation
│   ├── annotate.py                  # labelling tool (points for audit, 2-click boxes)
│   ├── train_obb.py                 # fine-tuning on São Paulo labels
│   ├── estimate_count.py            # difference / ratio / expansion + bootstrap
│   ├── check_detections.py          # precision check on a random sample of detections
│   ├── make_map.py                  # static + interactive maps
│   └── simulate_estimator.py        # validates the estimator on synthetic cities
├── models/                          # fine-tuned checkpoints
├── runs/                            # predictions, evaluations, training, estimates, logs
└── data/                            # orthophotos not versioned (large)
    ├── boundary/  reference/
    ├── tile_plan/
    ├── orthophotos_2017/
    └── annotation/                  # sets.csv, classes.txt, {audit,dev,train}/
```
