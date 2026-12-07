# Report: outdoor tennis courts in São Paulo

**English** | [Português](pt/report.md)

**Author:** [Lucas Barcelos](https://github.com/Lucas-023)

**Result.** About **1,486 outdoor tennis courts** in the municipality of São
Paulo (**95 % CI 1,320–1,706**), on the 2017 aerial
orthophotos. Counting only tennis-only courts, i.e. without multisport courts
painted with tennis lines: 1,217 (1,038–1,352).

**Conservative range: 1,124–1,724.** This is the interval before the audit
disagreements were re-examined (section 6). That review was done after seeing
the model's output, and every change it made went in the model's favour, so
this wider interval is the safer one to quote.

This document explains what was done, why, what the evidence says, and what is
still weak. The stage-by-stage technical description is in
[`pipeline.md`](pipeline.md); the court definition is in
[`annotation_guidelines.md`](annotation_guidelines.md).

---

## 1. Framing the question

- **"Exact" is not observable.** From the air, covered courts are invisible,
  trees and tower shadows hide some courts, and multisport courts are ambiguous.
  No public register of courts exists (OpenStreetMap has 640 inside the city,
  known to be incomplete). The defensible answer is an **estimate with an
  honest uncertainty**, plus a clear definition of what was counted.
- **Definition** (fixed before labelling): an outdoor surface marked for tennis.
  It includes **multisport courts** only if tennis lines are visible: the
  centre service line starting at the net, forming the T with the service line,
  or the doubles alleys. Courts with only a centre circle or basketball keys are
  not tennis. The estimate is reported for three definitions (main, without
  uncertain, strict) so the reader can pick.
- **Prior** (written down before any experiment):
  a Fermi bound of 10 to 100,000 and a gut range of 100–1,000. The final
  1,486 is just above that range: clubs and condominiums hold more courts than
  guessed, and OSM (640) misses more than half of them.

## 2. Design

**Why detection plus a statistical correction.** A detector alone is biased
(it misses some courts and invents others), and hand-counting the city
(22,000 tiles) is not feasible. A random audit sample alone is unbiased but very
noisy, because courts are rare and clustered in clubs. Combining them is
standard survey methodology (*model-assisted estimation*): the model gives a
count on every tile, and a random sample of hand-labelled tiles measures the
model's error, which is then added back.

**Grid and strata.** 1024 px tiles at 0.3 m/px (a court is ~79 × 37 px, within
the range of object sizes in DOTA); 40 m overlap, and a non-overlapping core per
tile against double counting. Urban tiles are processed in full; rural tiles
are sampled at random (not dropped). The building layer used to flag "empty"
tiles has holes, checked with OSM courts, so it is used to stratify, never to
exclude.

**Imagery.** 2017 survey for the whole city: the 2020 survey renders 3–4×
slower on the public server (≈35 h vs ≈10 h), and courts look the same at
0.3 m. The 2020 10 cm imagery was downloaded only where a human needed it to
decide doubtful courts.

**Sets.** Audit: 360 random tiles (300 urban, 30 + 30 rural), labelled first,
without pre-labels or any model, never used for tuning. Dev (100 tiles, 80 %
around OSM courts) for model and threshold choice; train (300 tiles, 2/3 around
OSM courts) for fine-tuning. Dev and train are enriched with courts on purpose:
there are only ~0.09 detected courts per urban tile, and most tiles have none.

## 3. Labelling

| Set | Tiles | Tiles with courts | Courts (tennis / multisport / uncertain) | Time |
|---|---|---|---|---|
| Audit | 360 | 13 | 8 / 5 / 1 (after adjudication, section 6: 10 / 4 / 1) | 52 + 76 + 18 min |
| Train | 300 | 170 | 538 / 18 / 1 | 121 min |
| Dev | 100 | 67 | 135 / 5 / 13 | 30 min |

Of the 15 audit courts, 11 have their centre in a tile core and are the ones the
estimator uses (section 6).

- **Tool.** `annotate.py` was written for this task: points for the audit
  (only the centre matters for counting), 2-click oriented boxes for train/dev,
  a 2017/2020 toggle, resumable, time logged per tile.
- **Finding: one look at 2017 imagery is not reliable for a human.** Of the 18
  marks of the audit's first pass, only 4 survived the review on the 2020 10 cm
  imagery; 3 of the removed ones had been marked as certain (futsal and
  basketball courts). The review also found **10 courts missed the first
  time**, all of which already existed in 2017: 14 courts in total. The 2020
  imagery was then used for every doubtful court in all sets (81 tiles of
  train/dev, downloaded on demand).
- **Truth is 2017.** A court built after 2017 is not counted; one demolished
  after 2017 is judged on the 2017 image.

## 4. Detector

YOLO11-OBB pretrained on DOTA v1, whose 15 classes include *tennis court*.
Oriented boxes separate adjacent courts in clubs and give length and width in
metres.

**How the fine-tuning was done** (`scripts/train_obb.py`; full configuration in
`runs/train/y11m_1024/args.yaml`):

- **Data.** The 300 train tiles (557 courts, 130 tiles with no court used as
  pure background) are used for fitting. The 100 dev tiles are used for
  validation after each epoch. The audit is never used.
- **Labels.** All three label classes (tennis, multisport, uncertain) are
  positives. They are written as DOTA class 4 (*tennis court*), so the
  pretrained head that already recognises tennis courts is kept instead of a
  new one being initialised. This is a design choice; the alternative
  (`--new-head`) was not run.
- **Augmentation.** Any rotation and both flips, since aerial imagery has no
  "up"; ±25 % scale; mosaic, switched off for the last 10 epochs; default
  colour jitter.
- **Optimisation.** AdamW, initial learning rate 0.002 with cosine decay,
  batch 8, 1024 px, 100 epochs (patience 25), mixed precision on one V100,
  seed 0.
- **Checkpoint.** `best.pt` is the epoch with the best validation score on dev.

**Dev results** with the counting metric: a detection matches a court if the
centres are within 5 m, only tile cores are scored, and uncertain courts are
ignored. 5 m is well below the 14–18 m between the centres of side-by-side
courts, so one box covering two courts does not match either.

| Model | F1 | Precision | Recall | Missed | False | Threshold |
|---|---|---|---|---|---|---|
| YOLO11s, DOTA zero-shot | 0.728 | 0.887 | 0.617 | 44 | 9 | 0.25 |
| YOLO11m, DOTA zero-shot | 0.761 | 0.806 | 0.722 | 32 | 20 | 0.15 |
| YOLO11s fine-tuned | 0.908 | 0.912 | 0.904 | 11 | 10 | 0.50 |
| **YOLO11m fine-tuned (chosen)** | **0.923** | 0.908 | **0.939** | **7** | 11 | **0.70** |

Ultralytics metrics of the chosen model on dev (all label classes as
positives): mAP50 0.934, mAP50-95 0.721. Training took 18 min; the best epoch
(81) was near the end, so longer training might add a little. YOLO11s stopped
early at epoch 64 (best at 39).

**The dev numbers are optimistic, not just slightly.**

- Dev chose the checkpoint, the model and the threshold.
- Dev was drawn mostly around OSM club courts, which are the easier ones.
- Train and dev tiles were kept disjoint, but neighbouring tiles overlap.
  17 of the 115 scored dev courts (15 %) also appear, labelled, inside a train
  image.

The unbiased measurement is the audit, and none of the 11 scored audit courts
appears in any train image. The fine-tuning gain (dev F1 0.76 → 0.92) is far
larger than these effects. The 11m vs 11s difference (7 vs 11 missed courts) is
within noise: 11m was chosen for its recall.

**Threshold.** On dev, F1 is almost flat between 0.25 and 0.75 (0.90–0.92), and
the scores saturate above that: true positives fall from 108 at 0.70 to 91 at
0.80 and 28 at 0.85. The difference estimator corrects the count's bias at any
fixed threshold, so the threshold only changes the variance. A threshold on the
flat part, away from this cliff, would be more robust.

## 5. City-wide count

The chosen model ran on all 16,833 downloaded tiles in 13 minutes
(21.8 tiles/s). After the threshold (0.70), the core rule and the city
boundary: **1,348 detections**, 1,347 urban, 1 rural (a futsal court in an
audit tile), 0 in forest and reservoirs.

The detections are very clustered: 46 % of them (622) are in only 135 tiles
with 3 or more courts (clubs and condominiums).

## 6. Estimate

**Difference estimator, per stratum s:**
`total_s = N_s × ( D_s / n_s + mean over the audit tiles of (true − predicted) )`:
the model's count per tile plus the average error per tile, measured where the
truth is known.

- **Unbiased.** Averaged over all possible random audits, it hits the true
  total whatever errors the detector makes. Its variance is that of the
  per-tile errors, small when the model is good.
- **Relative to the labels.** "True" means the audit labels: a court missed by
  both the model and the labeller is never corrected, so the estimate leans
  low.
- **CI.** It comes from a stratified bootstrap of tiles, not courts, because
  courts cluster in clubs.
- **Simulation.** A simulation on synthetic cities with the real tile plan chose
  this estimator ([`pipeline.md`](pipeline.md) §8). The intuitive ratio
  estimator, and above all its first version with a pooled rural correction,
  was biased upwards there. That simulation used a denser city than the real
  one (~0.25 vs ~0.09 courts per urban tile) and no club effect, so the CI's
  coverage in the real, sparse setting is not verified.

The other two columns are for comparison:

- **ratio:** the model's count × (true / predicted on the audit), i.e. the
  usual precision/recall correction;
- **expansion:** the mean of the true courts per audit tile × the number of
  tiles, ignoring the model.

| Definition | Difference estimate (main) | 95 % CI | Ratio | Expansion (no model) |
|---|---|---|---|---|
| main | **1,486** | 1,320–1,706 | 1,852 | 592 (269–1,023) |
| no uncertain | 1,432 | 1,297–1,616 | 1,684 | 538 (215–916) |
| strict | 1,217 | 1,038–1,352 | 1,010 | 323 (54–646) |

**Why the expansion estimate is so low: the audit drew a court-poor sample.**

- The model finds 8 courts in the 300 urban audit tiles. Its city-wide rate
  predicts about 25 (1,347 × 300 / 16,147).
- Drawing 300 random urban tiles with 8 or fewer detections happens about
  1 time in 100.
- The sampling code is a plain random draw, so this is bad luck, not a bug.
- The expansion estimate only sees the audit, so it inherits this. The
  difference estimator uses the model's count on every tile, so it does not.
  This is the reason to use the model at all.
- The ratio estimate amplifies the audit's 11-true-vs-8-predicted ratio, so
  its gap to the difference estimate is sampling noise, not the bias measured
  in the simulation (+5 %).

**What the correction rests on.**

- After adjudication, only 3 of the 300 urban audit tiles have a nonzero error.
  In each, the model missed one court (+1); no urban tile has a false positive.
- The CI's lower bound (≈1,347 urban) is therefore the raw count with no
  correction.
- One urban audit court is worth about 54 courts in the city (16,147 / 300).
  That is why a single label decision moves the estimate by ~50.
- No audit tile has more than 2 detections, so the model's error inside clubs,
  which hold 46 % of the detections, is not measured, and the CI does not
  include it.

**By stratum (main).**

- **Urban:** 1,508 (1,347–1,724).
- **Rural with buildings:** −22 (−82 to 15). Its only detection is a futsal
  false positive that happened to fall in an audit tile, so the number is noise
  around zero. The difference estimator is not clipped at zero, to stay
  unbiased; clipping would give 1,508.
- **Rural empty:** 0. There are 0 detections in the 522 sampled tiles and 0
  courts in the 30 audit tiles. This stratum adds no uncertainty to the total
  CI.

**Audit evaluation of the chosen model** (threshold 0.70; centres in cores):
8 true positives, 1 false positive, 3 missed (2 multisport courts and
1 uncertain).

- With the dev rule (uncertain ignored): precision 0.89, recall 0.80.
- With the uncertain court counted: recall 0.73.

The difference estimator does not use these rates. The bootstrap carries the
noise of the per-tile errors into the CI.

### Independent check: precision of the counted detections

200 detections drawn at random from the 1,348 were reviewed one by one
(`check_detections.py`): **185 tennis, 14 multisport, 1 uncertain, 0 false,
0 duplicates**. Precision 1.00 (Wilson 95 % CI 0.98–1.00); strict definition
0.925.

- **Lower bound.** This needs no recall at all: at least 0.98 × 1,348 ≈
  **1,320 real courts** are among the detections. It is the strongest piece of
  evidence that does not depend on the audit.
- **Total.** Dividing by a recall gives the total, but the result depends on
  which recall:
  - with the dev recall (0.939, optimistic, see section 4): 1,435;
  - with the audit recall (0.73, very noisy): ~1,850.

  The main estimate (1,486) lies inside this bracket.
- **Mismatch with dev and audit.** The check finds no false positives, while
  dev (11 of 119) and the audit (1 of 9) do. The review was not blind (the box
  was shown), so it may be lenient. Some dev "false positives" may also be
  courts the labeller missed; they were not re-examined.

### Audit adjudication (declared)

After the city run, the 6 audit disagreements between model and labels were
re-examined on 2017 + 2020 imagery, into a new folder (`labels_adjudicated`;
the first version `labels_reviewed` is kept):

- 2 "false positives" in tile 1230_27639 were real tennis courts missed by the
  labeller (service lines and T visible in 2020) → added;
- 1 court labelled multisport (1239_27615) turned out to be badminton (the
  centre line starts ~2 m from the net, not at the net) → removed;
- 2 multisport labels confirmed (tennis T over a basketball court), and the
  futsal false positive confirmed.

| Audit labels | Audit P / R (main) | Estimate (main) | 95 % CI |
|---|---|---|---|
| reviewed (before adjudication) | 0.67 / 0.60 | 1,432 | 1,124–1,724 |
| **adjudicated (reported)** | 0.89 / 0.73 | **1,486** | 1,320–1,706 |

**Why both versions are reported.**

- Reviewing only the disagreements favours the model: errors that the model and
  the labeller share are never re-examined.
- All three changes went in the model's favour.
- The higher lower bound (1,124 → 1,320) comes entirely from the 2 urban false
  positives that the review removed.
- The pre-adjudication interval, **1,124–1,724**, is therefore the conservative
  range. The two point estimates differ by only 54, one urban audit court.

## 7. Limitations

- **Imagery date.** The count is for 2017. Courts built or removed since are
  not reflected; re-running on newer imagery needs only the download step and
  inference.
- **Covered courts** are excluded by definition and invisible by construction.
- **Small, court-poor audit.**
  - 11 scored courts and only 3 tiles with an error carry the whole correction.
  - The CI is −11 %/+15 % and probably too narrow: the bootstrap cannot show
    variability that 3 events do not contain.
  - No club tile was drawn, so errors among adjacent courts are not measured.
- **Labeller error.** Courts missed by both the model and the labeller are not
  corrected (the first audit pass missed 10). The estimate is likely low with
  respect to this.
- **Adjudication after the fact** (section 6): quote the conservative range when
  in doubt.
- **Dev is optimistic** (selection on dev, OSM-enriched, 15 % of its courts seen
  in training); dev numbers are used only to compare models.
- **Multisport ambiguity.** The gap between main (1,486) and strict (1,217) is a
  definition question, not a model error; at 0.3 m the tennis lines of a
  multisport court are at the limit of visibility.
- **Single labeller.** All labels and checks are by one person; the planned
  blind re-labelling of 10 % of the audit (inter-rater agreement) was not done.
  The precision check was not blind.
- **One-sided tile core.**
  - Each tile's core is its lower-left part, so the 40 m margin exists only on
    the right and top. A court near the left or bottom edge of a core is seen
    cut in half in the tile that counts it.
  - This never causes double counting, but it can cost recall. The audit
    corrects the effect on the count, though not the noise it adds.
  - A margin of 20 m on every side would avoid it.
- **Tall buildings** lean and cast long shadows in the 2017 survey, which can hide
  courts in dense high-rise areas; such misses are corrected only to the extent
  that the audit contains them.
- **Rural strata** are estimated from samples. Rural uncertainty is not in the
  total CI, and the human check of the forest stratum is only 30 tiles.

## 8. What I would do next

1. **Enlarge the audit, stratified by the model's count.** Add tiles drawn from
   the groups "0 detections", "1–2" and "3 or more", weighting them in the
   estimator. This puts clubs in the audit and is the cheapest way to narrow
   the CI and make it honest.
2. Blind double-labelling of part of the audit to measure labeller error.
3. **Spatial split.** Rebuild train/dev with a buffer, excluding from train the
   neighbours of dev and audit tiles, and re-measure dev.
4. **Symmetric tile core** (20 m margin on every side), then a new city run.
5. Threshold sensitivity: report the estimate at 0.5 and 0.6. The simulation
   should be rerun in the real regime (sparse, clustered, recall lower in clubs).
6. Run on the 2020 survey (or newer) for an up-to-date count, and measure the
   2017 → 2020 change on the audit tiles.
7. Model ablations: new head vs reused DOTA head; a 1536 px input scale for
   small or faded courts.
8. Counts per district (needs the subprefecture polygons from GeoSampa).

## 9. Reproducibility and evidence

Every number above comes from a file in the repository or from a documented
command: see the [README](../README.md) demo guide. Fixed seeds: tile plan 42,
audit and dev sets 2017, train set 2018, training 0, bootstrap 0, precision-check
sample 0.
