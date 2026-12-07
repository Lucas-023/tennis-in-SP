# Annotation Guidelines: Outdoor Tennis Courts in São Paulo

These rules define **what counts as one outdoor tennis court** in this project.
They are used for every manual annotation (audit set, development set and
fine-tuning labels), so that two annotators applying them to the same tile
produce the same count, and so that the final number answers a well-defined
question.

All examples below are crops of the **2017 GeoSampa orthophoto**
(`Orto_PMD_RGB_2017`) at **0.3 m/pixel**, the exact imagery and resolution the
model and the annotators see. Each crop covers roughly 100 m × 100 m.

---

## 1. Principles

1. **Decidable from the image alone.** A rule may not depend on information the
   orthophoto does not show (is the court used? is it public? who owns it?).
2. **Faithful to the question.** "Outdoor tennis court" = a playing area laid out
   for tennis, with no roof over it.
3. **Reproducible.** When in doubt, the rule must say what to do (count, do not
   count, or flag as `uncertain`), not leave it to taste.

## 2. Definition

> **One court** = one playing area **marked for tennis**, **uncovered**, and
> **recognisable as a tennis court on the image**.

The unit is the playing area, not the facility: a club with 12 courts counts 12.

## 3. Decision table

| Case | Count? | Notes |
|---|---|---|
| Dedicated tennis court, any surface (clay, hard, synthetic grass) | **Yes** | The central case |
| Several courts side by side on one slab | **Yes, each = 1** | Count playing areas, not slabs |
| Court on a building roof, uncovered | **Yes** | Location does not matter |
| Private residential court | **Yes** | Ownership does not matter |
| Multisport court with **tennis lines visible**: the centre service line starting at the net (the T with the service line) or the doubles alleys | **Yes, flag `multiuso`** | Reported with and without |
| Multisport court **without** visible tennis lines (only a centre circle, basketball keys) | **No** | Basketball / futsal only |
| Badminton court (centre line starts ~2 m from the net, not at it) | **No** | Different sport; easy to confuse with a T |
| Volleyball court (attack lines ~3 m from the centre line) | **No** | Different sport |
| Worn / abandoned court, still recognisable as tennis | **Yes** | "Exists", not "in use" |
| Court no longer recognisable (no lines, overgrown, resurfaced) | **No** | |
| Partly hidden by trees or shadow, identity certain | **Yes** | Box the whole court |
| Partly hidden, identity doubtful | **Yes, flag `uncertain`** | Reported with and without |
| Covered by a roof, sports hall, tent, translucent cover or air dome | **No** | The challenge's exclusion |
| Padel (20 × 10 m, glass walls) | **No** | Different sport |
| Beach tennis (sand, no fixed lines) | **No** | Different sport |
| Pickleball / mini-tennis (≈ 13 × 6 m) | **No** | Different sport / size |
| Practice wall, unmarked area, court under construction without lines | **No** | Not a court yet |
| Court whose centre is outside the municipality boundary | **No** | Same rule as the pipeline |

## 4. How to draw the box

- **Oriented bounding box (OBB)** on the **outer lines of the playing area**:
  baselines and doubles sidelines, ≈ 23.8 m × 11.0 m (≈ 79 × 37 px at 0.3 m).
  Do **not** include the run-off area or the fence.
  *Why:* the box size becomes standard (≈ 261 m²) and it matches how DOTA labels
  tennis courts. (A geometric filter on area and aspect ratio was planned on
  this basis but not applied.)
- **Occluded courts:** draw the box over the **whole** court, inferring the
  hidden part from the visible lines and the court's standard size.
- **Adjacent courts:** one box per playing area; boxes may touch but should not
  overlap.
- **Tiles overlap by 40 m.** Annotate every court visible in a tile, including
  courts cut by the tile border if more than half is visible. Double counting is
  removed later by the *core* rule (a court counts only in the tile whose core
  contains its centre), not by the annotator.
- **Labels.** The YOLO-OBB format has no attributes, so the two flags are
  encoded as label names (class ids in `classes.txt`):

  | id | label | meaning |
  |---|---|---|
  | 0 | `tennis_court` | normal case |
  | 1 | `tennis_court_multiuso` | multisport court with visible tennis lines (T or doubles alleys) |
  | 2 | `tennis_court_uncertain` | identity doubtful (occlusion, faded lines) |

  For training all three are merged into one class; for evaluation and the final
  estimate they are kept apart to report totals with and without 1 and 2.
- Padel, basketball, pools, etc. are **not** labelled: they are negatives.
- **Reference date:** 2017 (the imagery). The 2020 10 cm imagery is used only
  to decide doubtful courts; a court built after 2017 is not counted. The
  2017 → 2020 change was not measured.

## 5. Examples

### Counted

| | |
|---|---|
| ![](img/annotation/count_dedicated_hard.jpg) | **Dedicated hard courts.** Each blue playing area inside the green surround is one court: count 3. |
| ![](img/annotation/count_adjacent_clay.jpg) | **Adjacent clay courts.** One slab, many courts: each playing area (separated by the lines and net posts) counts 1. |
| ![](img/annotation/count_rooftop.jpg) | **Rooftop courts.** Two green courts on top of a building, uncovered: count both. |
| ![](img/annotation/count_residential.jpg) | **Residential court.** A private court in a house garden counts like any other. |
| ![](img/annotation/degraded_counts.jpg) | **Worn court, still recognisable.** The faded red/green court to the right of the soccer pitch still shows its tennis lines: count. |
| ![](img/annotation/occluded_shadow.jpg) | **Shadow of a tower.** Part of the court is in the shadow but its identity is certain: count and box the whole court. |
| ![](img/annotation/occluded_trees.jpg) | **Low contrast among trees.** Dark green court in a residential garden, lines faint and edges close to the canopy: count. Hard case for the detector, easy for a human. |

### Not counted / needs care

| | |
|---|---|
| ![](img/annotation/covered_hall.jpg) | **Covered hall.** Whatever is under the roof (here, padel courts according to OpenStreetMap) is invisible and covered: do not count. |
| ![](img/annotation/shadow_and_roof.jpg) | **Roof next to courts.** The clay courts (right) count; the large grey roof (left) may cover courts, but covered courts are excluded by definition. |
| ![](img/annotation/tennis_vs_basketball.jpg) | **Tennis vs basketball.** The two blue courts are tennis (count); the green court with a centre circle is a basketball/multisport court with no tennis layout (do not count). |
| ![](img/annotation/multiuso.jpg) | **Multisport courts.** The two green courts (lower left) show basketball keys. Count them only if tennis lines are visible (the T or the doubles alleys), flagged `multiuso`. At 0.3 m the tennis lines here are not distinguishable: check the 2020 10 cm imagery; if still not visible, do not count. The clay courts above count normally. |
| ![](img/annotation/degraded_not_recognizable.jpg) | **No longer recognisable.** OpenStreetMap still tags a tennis court here, but the image shows only bare concrete with faint marks: do not count. |
| ![](img/annotation/osm_no_court.jpg) | **OpenStreetMap error / outdated.** Tagged as a tennis court, but no court is visible: do not count. OSM is a weak label, never ground truth. |
| ![](img/annotation/temporal_beach_2017.jpg) | **Built after 2017.** OpenStreetMap shows beach-tennis courts here today; in 2017 it was a vacant lot. Annotate what the 2017 image shows (nothing). |

## 6. Quality control

- Annotate the **audit set** (random tiles) **before** running any model on it,
  and never use it to tune thresholds.
- Every tile in the audit set is reviewed exhaustively: an empty tile is an
  explicit "zero courts" answer, recorded as such.
- Doubtful courts are decided on the 2020 10 cm imagery (key `t` in
  `annotate.py`); the audit was fully reviewed this way.
- Planned but **not done**: a second pass over a random 10 % of the audit tiles
  (ideally by another person) to measure annotation agreement.
