# V1 Interpolated Enhancement Model: Indicator IDW

Status: draft 1 (v1) is the baseline; v2 (Federal and Tribal excluded from interpolation) is described under "V2" below. Both production fills are complete. Tuning, other candidate models and their comparison are scoped under "Next steps" and not started.

## Purpose

`US_Final_Encoded.tif` carries two classes of unknown forest ownership. Class -99 is missing or incomplete ownership attributes and class -98 is no spatial parcel coverage. V1 estimates the ownership of those pixels from the nearby known-owner forest pixels and writes a filled raster. Non Forest and Water stay ownership-agnostic.

## Method

1. **Collapse.** The 234-value national raster becomes 10 classes (`collapse_forest_raster.py`).

   | Value | Class | Role |
   | --- | --- | --- |
   | 1-6 | Family, Corporate, Federal, State, Local, Tribal | Donors: known-owner forest |
   | 7 | Unknown (Missing Attributes, -99) | Target |
   | 8 | Unknown (No Parcel Coverage, -98) | Target |
   | 9, 10 | Non Forest, Water | Neither donate nor block |
   | 11 | Held-out synthetic gap | Target, validation raster only |

2. **Fill.** Each target takes the donor class with the largest summed `1 / distance^power` weight within `max_distance_px`. It is a radius-limited indicator IDW on the raster grid, computed per class with FFT convolution. Defaults are power 2 and a 500 px (15 km) cap.
   - It runs in a single pass, so only original known pixels donate.
   - Ties go to the lowest class value.
   - A target with no donor in range keeps its class (7, 8 or 11) and is counted as unfilled.
   - Tiles read a halo equal to the cap, so results do not depend on tile size. A test checks that tiled output equals single-block output and that an FFT result equals brute-force IDW.
   - Classes 7 and 8 are treated identically; they differ only for visualization.
3. **Validate.** The validation raster cuts synthetic disc-shaped gaps from known classes 1-6 and sets them to 11. Their true classes go to a separate truth raster (`make_validation_raster.py`). Gap sizes follow the measured national distribution of real unknown patches. The filled result is scored against the truth raster, and the production raster never contains synthetic gaps.

## Pilot validation result

Settings: power 2, cap 500 px, seed 21. The window is 8192 x 8192 px (about 246 km square) at `[118272, 40960]` on the eastern side. There were 24,938 patches, 1,337,454 target pixels and 329,008 scored held-out pixels. The fill left no pixels unfilled. The score is in the validation `idw` folder as `US_Final_Collapsed_Forest_validation_s21_idw_score.json`.

**Overall accuracy: 81.8%.** Unfilled pixels would count as wrong.

| True class | Held-out px | Recall | Precision |
| --- | --- | --- | --- |
| Family | 111,596 | 68.2% | 87.1% |
| Corporate | 96,507 | 78.8% | 86.7% |
| Federal | 109,213 | 97.5% | 74.5% |
| State | 11,203 | 89.9% | 95.7% |
| Local | 489 | 68.3% | 98.5% |
| Tribal | 0 | n/a | n/a |

Main confusions, in pixels: Family predicted as Corporate (11,456), Corporate as Family (8,210), and Corporate as Federal (12,149).

### How to read it

- **Federal recall is inflated.** Large contiguous Federal patches are sampled more often (holdout rate 1.32% vs 0.39% for Family), and a large block is easy to infer from its neighbors. Federal precision of 74.5% shows it absorbs other classes.
- **Family and Corporate interleave.** They are the hardest pair to separate spatially.
- **Local has only 489 held-out pixels**, so its recall is noisy, and Tribal had none in this window. A western window with Tribal land was used to check the holdout code, but it has not been scored with IDW.
- **The holdout under-fills.** It reached 0.60% against a 1% target, which is accepted for the pilot.
- **No baseline.** I did not compute a majority-class or nearest-donor baseline, so 81.8% is not yet compared with anything.
- **One window and one seed**, so there is no variance estimate.

## Known limits

- **Global model.** One power and cap are applied nationwide. East and west likely differ and regional tuning is deferred.
- **Distance cap.** The 500 px default was not tuned. The sensitivity sweep over power and cap is deferred. Earlier raster statistics showed a median nearest-donor distance of about 7-40 px and a maximum seen of about 451 px.
- **Donor mix.** About 21% of -98 pixels and 46% of -99 pixels have a public (Federal, State, Local or Tribal) nearest donor.
- **No confidence output.** The raster gives a class per pixel without a probability or distance-to-donor layer.
- **Barriers.** Roads, water and non-forest do not block donors.
- **Truth.** The truth for held-out pixels comes from the pipeline's own known labels, so errors in those labels carry through.

## Reproducing

Run from `packages\` (relative data paths still resolve against the repo root).

```text
python -m interpolated_enhancement.src.scripts.collapse_forest_raster
python -m interpolated_enhancement.src.scripts.measure_gap_sizes
python -m interpolated_enhancement.src.scripts.make_validation_raster --window 118272,40960,8192,8192 --seed 21
python -m interpolated_enhancement.src.scripts.interpolate_unknown_forest --input-path <validation.tif> --truth <truth.tif> --output-dir <dir>
python -m interpolated_enhancement.src.scripts.interpolate_unknown_forest --tile-size 4096 --workers 6
```

`--tile-size 4096` was about 3x faster than 1024 with identical output. `--workers` runs tiles in parallel, each worker using about 3 GB at tile size 4096. On the pilot raster, 4 workers cut a 2048-tile run from 100 s to 38 s.

## Production run

Input `outputs\2025\stitched\US_Final_Collapsed_Forest.tif`, output `outputs\2025\stitched\interpolation\US_Final_Collapsed_Forest_idw.tif` (490 MB, same grid, CRS and nodata as the input). Settings: power 2, cap 500 px, tile size 4096, 6 workers. It ran in about 43 minutes over 912 tiles, of which 336 had no unknown pixels.

Of 70,299,078 unknown pixels, 70,299,028 were filled. 50 pixels (46 in class 7, 4 in class 8) had no donor within 500 px and keep their original class. No other pixel changed, and Non Forest, Water, nodata and known-owner pixels are identical to the input.

| Class | Pixels added | Share of filled |
| --- | --- | --- |
| Family | 44,284,846 | 63.0% |
| Corporate | 16,374,311 | 23.3% |
| Federal | 4,682,795 | 6.7% |
| State | 4,149,233 | 5.9% |
| Local | 516,699 | 0.7% |
| Tribal | 291,144 | 0.4% |

This is draft 1. It is unscored nationally; the only accuracy evidence is the eastern pilot window above. The v1 outputs are kept as written (`interpolation\`, `validation\`). The sections above describe v1 only; the code now implements v2.

## V2: Federal and Tribal excluded from interpolation

Assumption: the PAD-US and tribal overlays already cover all known Federal and Tribal land, so unknown forest is not Federal or Tribal. In v2 the donors and the only predictable classes are Family, Corporate, State and Local (1, 2, 4, 5). Federal (3) and Tribal (6) pixels never donate, are never predicted and are never changed. Like Non Forest, they neither donate nor block. Synthetic gaps are held out only from classes 1, 2, 4 and 5; gap discs may overlap Federal and Tribal land but those pixels are not held out. Scoring covers the four classes. Everything else is unchanged (power 2, cap 500 px, same window and seed 21).

Outputs: `validation_v2\` (validation raster, truth, `idw\` score) and `interpolation_v2\` (national fill, log, `_state_counts.csv`).

### Pilot result (window 118272,40960,8192,8192, seed 21)

16,035 patches, 1,232,407 target pixels, 223,961 scored held-out pixels, none unfilled. **Overall accuracy: 89.7%** (v1: 81.8%). The two numbers are not directly comparable: v2 scores four classes on a different set of held-out pixels, and the easy-to-infer Federal patches are no longer in the score.

| True class | Held-out px | Recall | Precision |
| --- | --- | --- | --- |
| Family | 126,596 | 95.6% | 87.5% |
| Corporate | 86,071 | 81.0% | 92.5% |
| State | 10,851 | 91.3% | 99.2% |
| Local | 443 | 61.6% | 92.5% |

Family dominates the held-out pixels, so its high recall is partly a majority-class effect. Corporate predicted as Family (16,332 px) is the main confusion. Local has only 443 held-out pixels, so its recall is noisy. This is still one window and one seed, with no baseline.

### National production run

Settings as v1 (tile size 4096, 6 workers); it ran in about 35 minutes over 912 tiles. Of 70,299,078 unknown pixels, 70,222,433 were filled and **76,645 were left unfilled** (76,149 in class 7, 496 in class 8) because no Family, Corporate, State or Local donor lies within 500 px; they are deep inside Federal or Tribal land. v1 left 50. No pixel outside classes 7 and 8 changed, and the grid, CRS and nodata match the input.

| Class | Pixels added | Share of filled |
| --- | --- | --- |
| Family | 46,381,858 | 66.1% |
| Corporate | 18,043,319 | 25.7% |
| State | 5,226,444 | 7.4% |
| Local | 570,812 | 0.8% |
| Federal | 0 | 0% |
| Tribal | 0 | 0% |

The unfilled pixels are a decision for later: raise the cap for them, or leave them as Unknown. v2 is unscored nationally; the only accuracy evidence is the pilot window above.

## Next steps: tuning and model comparison (scoped, not started)

V1 (indicator IDW, power 2, 500 px cap) is the baseline. The plan is to tune it with a sensitivity analysis, select other candidate models and tune each the same way, then compare all of them on the same holdouts and choose one. Everything below is proposed and needs approval before it is built. It reuses the existing runners and the score JSON; no new framework.

1. **Common evaluation set.** All models are scored on the same validation rasters and truth rasters: several 8192 px windows across regions (at least east, Midwest, mountain west, Pacific, and a Tribal-heavy window) and 3 or more seeds per window. Report the mean and spread per window, so a result is not one lucky seed. Keep the holdout settings fixed (it under-fills to about 0.6%, accepted for the pilot) so runs stay comparable. Split the windows into tuning windows and comparison windows, so a model is not chosen on the same windows it was tuned on.
2. **Metrics.** For every run record accuracy, balanced accuracy (mean per-class recall, because Family dominates), per-class recall and precision, the confusion matrix, the unfilled count and runtime. Break results down by distance to the nearest donor, patch size (the measured gap-size bins), region and class. Select by balanced per-class performance, not overall accuracy alone.
3. **Tune v1 (IDW).** Sensitivity analysis over power (for example 1, 2, 3) and distance cap (for example 100, 250, 500, 1000 px), run with `--tile-size 4096`. The untuned v1 stays in every comparison as the reference. Add two cheap floor references on the same holdouts: nearest known donor and majority class in the radius.
4. **Candidate models.** Choose other approaches to compare against v1. Indicator kriging is the first (it needs the `pykrige` install, which requires approval at that point). Further candidates are to be decided. Each candidate gets its own sensitivity analysis over its own parameters, on the tuning windows, before it is compared.
5. **Compare and select.** Score every tuned model side by side on the comparison windows, with the same metrics and breakdowns, plus runtime and memory for a national run. Pick the model that is best on balanced per-class accuracy at an acceptable cost, and record the choice in this folder.
6. **Thresholds.** Use the breakdowns to decide the production rules: the accuracy needed for use, and whether to leave a pixel unknown when the nearest donor is farther than some distance or the winning weight share is too low. That needs a confidence layer (winner share or distance to nearest donor); add it only if the breakdowns show it separates good fills from bad ones.
7. **Regional models.** Compare one global setting against per-region settings (for example per region or ecoregion) for the leading models. East and west likely behave differently. Move to regional or local only if the gain beats the added complexity.
8. **Donor rules.** Check whether non-forest and water should act as barriers, and whether the owner classes that donate to -98 pixels should differ from -99 (they are treated identically today).
9. **Product decisions.** Decide the class 8 color, whether the existing 234-value dictionary and map should also split Unknown Forest into -98 and -99, and how to present the filled classes as modeled rather than observed.

Per-run score files and a summary table would go under `outputs\2025\stitched\validation\sensitivity\`.
