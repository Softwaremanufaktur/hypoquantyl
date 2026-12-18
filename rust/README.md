# HypoQuantyl in Rust (work in progress)

A rewrite of HypoQuantyl in Rust, so it runs faster and, once finished,
without MATLAB. It is done part by part. Until it is finished, the finished
parts plug into the MATLAB pipeline.

## Status

| Part | MATLAB | Rust |
|---|---|---|
| Tracking midline points between frames | `trackingWholeCurve.m` and what it calls | **done** (`src/tracking.rs`) |
| Velocity and REGR from tracked points | `trackingProcessor.m` [with `fitFLF.m`, `flf.m`] | **done** (`src/kinematics.rs`) |
| Averaging over seedlings, units | `averageTracking.m`, `getConversionFunctions.m` | done in Rust (`average`, `Units`); MATLAB still uses its own until the whole pipeline runs in Rust |
| Segmentation, lower hypocotyl | `segmentLowerHypocotyl.m` [`mask2clipped.m`] | **done** (`src/lower.rs`), matches MATLAB on real data within 1e-13 px |
| Segmentation, upper hypocotyl | `segmentUpperHypocotyl.m` and the models in `HQ.mat` | **done** (`src/upper.rs`, `src/nets.rs`); only `nopts = 0` [no optimizer]. Matches MATLAB on real data: whole segmentation within 5e-5 px [single-precision networks], everything after the networks within 1e-11 px |
| Finding seedlings, cropping | `imagePreprocessor`, `Experiment`/`Genotype`/`Seedling`/`Hypocotyl` classes | **done** (`src/prep.rs`); boxes, crops and masks match MATLAB exactly on the reference frames |
| Flip fix, remapping onto the frame | `HypoQuantyl.m`, `flipSegmentation.m`, `getDomainInputs_remote.m` | **done** (`src/flipfix.rs`, `src/remap.rs`); remapping within 4e-13 px |
| The whole pipeline without MATLAB | `HypoQuantyl.m`, `show_results.m` | **done**: `hq run` (`src/pipeline.rs`, `src/output.rs`, `src/plot.rs`) |
| Bending: tip angle and curvature | new, not in MATLAB before | **new** (`src/bending.rs`): in `hq run`, and in HypoQuantyl.m through `hq bending` [`hqBendingRust.m`] |

Tracking was done first because it takes most of the run time, and it does
not need the trained models from `HQ.mat`.

The geometry of the upper segmentation (patches, smoothing, midline,
flipping) was checked step by step against the original MATLAB functions.
The neural nets and the model layout can only be checked with the real
`HQ.mat`, which needs MATLAB once: see "Segmentation" below.

## Results: close, not identical

Tracked positions match MATLAB's closely but not exactly. The point search
uses MATLAB's `patternsearch`, which is closed source. The Rust search follows
its documented default algorithm, but small differences (how MATLAB scales its
search steps, rounding) can make it end at a slightly different point within
the tolerances. Everything else (image sampling, midline curves, `fminbnd`)
follows the MATLAB code step by step.

The velocity fit differs in method, not in aim: MATLAB fits the growth curve
with `patternsearch` and an augmented Lagrangian for the apex constraint; Rust
uses a short pattern search followed by Levenberg-Marquardt, which is much
faster (about 0.1 s per window instead of seconds). Both look for the same
best fit, so profiles should agree where MATLAB's search converged. Smoothing,
outlier filling (`fillmissing` spline), `fspecial('disk')` and cubic
resampling follow MATLAB.

Before relying on it, compare a run with `rust = 0` and one with `rust = 1` on
the same data (see below).

## Using it from MATLAB

1. **Install Rust once** (free): see https://rustup.rs. On macOS, paste this
   into the Terminal and accept the defaults:

   ```bash
   curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
   ```

   On Windows, run `rustup-init.exe` from that site; it may also install the
   Visual Studio C++ Build Tools.
2. **Build the tool**: in MATLAB, open `build_rust.m` in the HypoQuantyl folder
   and press **Run**. The first build downloads a few libraries and takes a
   few minutes. After an update of HypoQuantyl [git pull], HypoQuantyl
   rebuilds the tool by itself on the next run.
3. **Switch tracking to Rust**: in `hypoquantyl_parameters_script.m`, set
   `rust = 1;` and run HypoQuantyl as usual.

Tracking and the velocity/REGR step then run in the compiled tool, using all
CPU cores. It needs neither
the Parallel Computing Toolbox nor the Global Optimization Toolbox, and each
extra core costs almost no memory (threads share it, unlike MATLAB workers).

To undo: set `rust = 0;`. To remove the tool, delete the folder
`rust/private`.

### Bending in HypoQuantyl.m

HypoQuantyl.m measures the tip angle and curvature [see "Bending" under
`hq run` below] after tracking, with the same Rust code, whether `rust` is 1
or 0: `hqBendingRust.m` [`helpers/tracking`] writes the midlines to a job
file, runs `hq bending` and reads the result back, as `hqTrackRust.m` does
for tracking. It takes well under a second. The settings are in
`hypoquantyl_parameters_script.m`:

| Setting | Default | |
|---|---|---|
| `btip` | 1 | tip angle on [1] or off [0] |
| `bcrv` | 1 | curvature on [1] or off [0] |
| `bskp`, `blen` | 0.5, 0.5 | the straight part below the hook: starts `bskp` mm below the apex, `blen` mm long |
| `bpos` | `'right'` | side of the image that counts as positive |
| `bsmth` | 0.1 | smoothing along the midline before the curvature [mm] |
| `bfrm` | 1 | curvature smoothing over frames [1: none] |
| `bpts` | 200 | points along the midline in the curvature maps |

With `sav = 1` the result is saved as `BEND` in
`<odir>/output/<date>/bending/<date>_bending_<experiment>_<N>genotypes.mat`,
and `show_results` plots it next to velocity and REGR when it finds that
file. `HQ.bending` holds it too. Parameter scripts without these settings
measure no bending.

### Segmentation (experimental)

The Rust tool cannot read `HQ.mat`: its neural nets and PCA models are
MATLAB objects. They are written once into plain files:

1. In MATLAB, open `export_for_rust.m` in the HypoQuantyl folder and press
   **Run**. It writes `rust/export` [a few minutes], with the MATLAB results
   of a few sample frames for checking.
2. Open `compare_rust_segmentation.m` and press **Run**. It segments the first
   frames of the sample set with MATLAB and with Rust and shows how far apart
   the results are and how long each took.
3. If the results agree, set `rustseg = 1;` [and `nopts = 0;`] in
   `hypoquantyl_parameters_script.m`. Each genotype is then segmented in one
   call to the tool, on all cores.

Please also push `rust/export` to the `rust` branch, so the Rust tests can
check against it. Run `export_for_rust.m` again whenever `HQ.mat` changes.
To undo: set `rustseg = 0;`; delete `rust/export` to remove the export.

### Comparing with MATLAB

1. Run HypoQuantyl with `rust = 0;`, then with `rust = 1;`, on the same data.
2. Compare the "FINISHED TRACKING! [... hrs]" times in the Command Window.
3. Open both tracking result files with `show_results.m` and compare the
   velocity and REGR plots.

## Without MATLAB: `hq run`

`hq run` does all of HypoQuantyl.m and show_results.m on its own: it finds
the seedlings in the frames, segments them, tracks the midlines, fits the
growth curves and averages velocity and REGR. It only needs the models
export in `rust/export` [`models.json` and `models.bin`, already in the
repository].

```bash
cd rust
cargo build --release
private/target/release/hq init hq.toml
```

`hq init` writes a settings file with every setting and its default [the
values of `hypoquantyl_parameters_script.m`; the same file is
`hq.example.toml`]. Set the image folder in it:

```toml
[data]
images = "/Users/me/sampledata/images/single/dark/cry1"
```

`images` is a folder of genotype folders that hold the frames [`*.TIF`], or
one genotype folder. Instead, `path_to_data` and `tset` pick the folder the
way HypoQuantyl.m does. Then:

```bash
private/target/release/hq run hq.toml
```

For each genotype, `hq_output/<genotype>/` [next to the settings file] gets:

| File | What |
|---|---|
| `velocity_regr.png` | the velocity and REGR maps of show_results.m |
| `velocity.csv`, `regr.csv` | the average maps in mm / h and % / h: a row per distance from the apex [first column, mm], a column per hour [first row] |
| `velocity_sem.csv`, `regr_sem.csv` | their standard errors |
| `lengths.csv` | midline length of each seedling in each frame [mm] |
| `tip_angle.csv`, `tip_angle_relative.csv`, `tip_angle.png` | bending: the tip angle per frame [degrees], and its change since the first frame [see "Bending" below] |
| `curvature.csv`, `curvature_sem.csv`, `curvature.png` | bending: the average curvature map [degrees / mm], a row per distance from the apex, a column per frame |
| `results.json` + `results.bin` | everything else: boxes, midlines and contours on the frames, flip directions, tracked points, fits, the maps of each seedling |

In MATLAB, `readmatrix('velocity.csv')` reads a table, and
`R = hqReadResults('hq_output/<genotype>')` [`helpers/filesort`] reads
`results.json` with all arrays in place, e.g. `R.stats.velocity` or
`R.seedlings(1).midlines(:,:,5)`.

To check `hq run` against HypoQuantyl.m on the same images, run
`compare_hq_run` in MATLAB [HypoQuantyl folder] and pick the MATLAB tracking
file [`<odir>/output/<date>/tracking/<date>_tracking_<...>.mat`, where
`odir = pwd` is MATLAB's Current Folder during the run] and the `hq_output`
folder of the genotype. It prints the differences in midlines, lengths,
velocity and REGR, and shows both maps side by side.

Unlike HypoQuantyl.m, each genotype folder is analysed and averaged on its
own [HypoQuantyl.m tracks the first genotype only]. `exclude = [5]` under
`[data]` leaves seedling 5 out of the average [`iex`]. The plot's length axis
shows the real length the maps cover; show_results.m labels it 0 to 2 mm
whatever it is.

### Bending

`[bending]` in the settings switches two measurements on or off [both on by
default]; both come from the midline of each frame, so they cost almost no
time:

- **Tip angle** [`tip_angle = true`]: the direction of the straight part
  below the apical hook, from `skip_mm` [0.5] to `skip_mm + length_mm` [1.0]
  mm along the midline from the apex, fitted as a straight line. In degrees
  from straight up; positive when the hypocotyl leans to the `positive`
  side of the image [`"right"` or `"left"`]. `tip_angle.csv` has the angle
  of each seedling in each frame with the mean, standard error and number
  of seedlings; `tip_angle_relative.csv` the same minus each seedling's
  first angle [the bending since the start]. `tip_angle.png` plots both
  over time, the mean with its standard error as a band and each seedling
  as a thin line.
- **Curvature** [`curvature = true`]: how fast the direction turns along the
  midline, in degrees per mm, at each distance from the apex and in each
  frame: positive when, going up towards the apex, the hypocotyl turns to
  the `positive` side, so the curvature added up over a stretch is the
  change of angle over it. The midline is smoothed over `smooth_mm` [0.1]
  first; `smooth_frames` averages over neighbouring frames. The maps run
  from the apex down to the shortest midline of the averaged seedlings.
  The hook shows as a strong curvature at the top.

Seedlings in `exclude` stay out of the averages, but unlike velocity and
REGR, seedlings that could not be tracked are kept: bending needs only the
midlines. A frame without a midline [or with one too short] is NaN.

Two things to know:

- The upper and lower midlines are joined `hypocotyl_length` [250 px, 1.36
  mm at 184.5 px/mm] below the top of the seedling. The join can show as a
  small curvature stripe at that distance in every frame; it does not
  touch the tip angle with the default 0.5 to 1.0 mm.
- The upper segmentation was trained on upright seedlings. In a test with
  a frame turned step by step, it held up to about 20 degrees of tilt and
  failed at 22. Check strongly bent seedlings [`upper_score` per frame in
  `results.json` shows such failures as very large values].

In MATLAB, `R.bending.tip_angle.per_seedling` [seedlings x frames],
`R.bending.curvature.average` and so on hold the same numbers.

Not ported: the segmentation optimizer [`nopts > 0`] and the score that
MATLAB recomputes for flip-fixed frames [the frame keeps the score of its
prediction; the score is only reported, never used].

## Whole plates: `hq plate`

`hq plate` is for photos of a whole plate with many seedlings, taken over
time [e.g. one photo per hour]. It needs no models and no MATLAB. It
finds each hypocotyl as a bright thin line, follows it through the frames,
and measures growth and bending:

- **velocity and REGR along the hypocotyl** [KymoRod-like]: marks on the
  hypocotyl are matched between frames `window_hours` apart, which gives how
  fast each point moves away from the apex; the slope of that velocity is the
  relative elemental growth rate [% / h];
- **tip angle and curvature**, the same measures as `hq run`.

```bash
hq plate init plate.toml     # every setting, with its default
# set [data] images and [detection] pix_per_mm, then
hq plate plate.toml
```

### Picking seedlings

1. Run once with `select = []` and `exclude = []`. `overview.png` shows
   the first and last frame with every seedling found and its number:
   red is analysed, orange is left out automatically [the reason is in
   `seedlings.csv`], grey is left out by `select` / `exclude`. A seedling
   not found in that frame is drawn dashed, with its midline from the
   nearest frame it was found in, so every number shows in both.
2. If needed, run again with `select = [3, 4, 5, 7, 15, 45]` [only these]
   or `exclude = [12, 30]` [all but these]. Seedlings picked with `select`
   are analysed even when they would be left out automatically.

The numbers stay the same as long as the images and the `[detection]` and
`[tracking]` settings stay the same: rows from the top, left to right in a
row.

### The cut-offs

All of them are settings in `plate.toml`:

| setting | default | what it does |
|---|---|---|
| `detection.pix_per_mm` | 30 | image scale; measure it on a ruler |
| `detection.ridge_percentile` | 97 | a line must be this bright [ridge filter, percentile of the image] somewhere |
| `detection.ridge_low_percentile` | 93 | ...and this bright everywhere along it |
| `detection.min_contrast` | 0.5 | least contrast, x the median of all lines |
| `detection.max_width` | 1.6 | wider is a blurred ghost, x the median width |
| `detection.border` | 0.03 | lines this close to the image edges are the plate rim [fraction of the width] |
| `detection.min_length_mm` | 2 | shortest hypocotyl |
| `detection.extend_apex` | false | follow faint, bent tops past the apex |
| `detection.extend_threshold` | 0.7 | how faint the top may be [higher stops sooner] |
| `tracking.max_shift_px` | 20 | largest move of a midline between frames |
| `tracking.min_frames` | 0.5 | a seedling must be found in this fraction of the frames |
| `growth.window_hours` | 4 | time between the frames compared |
| `growth.max_mm` | 12 | how far down from the apex |

A seedling is also left out of growth when it has too few frames, too few
matched marks, no growth at the base, or an unsteady velocity.

`extend_apex` is off because, on the test series, it often ran on into the
cotyledons: tip angles and REGR got noisier. Strongly bent tops [~90°] are
then cut at the bend.

### Output

| file | content |
|---|---|
| `overview.png` | first and last frame, numbered midlines [dashed: not found in that frame] |
| `previews/` | every frame with its midlines [`previews = true`] |
| `seedlings.csv` | number, used or not and why, frames found, apex position |
| `lengths.csv` | midline length [mm] per seedling and frame |
| `velocity.csv`, `regr.csv`, `growth.png` | velocity [mm / h] and REGR [% / h] against the distance from the apex |
| `regr_map.csv`, `regr_map.png` | average REGR over time and distance |
| `tip_angle*.csv`, `curvature*.csv`, `*.png` | bending, as in `hq run` |
| `results.json` | settings and every number above |
| `midlines.json` | the midlines as an `hq bending` job |

On a 24-frame series of 3727 x 3062 photos this takes about 25 s on 4 cores.

## The other commands

The tool can also run parts of the pipeline for MATLAB:

```bash
cd rust
cargo build --release
private/target/release/hq track job.json result.json
```

`job.json` lists each seedling's frame images and the midline of each frame:

```json
{
  "params": {"npcts": 61, "dsk": 12, "dres": 130, "symin": 1, "symax": 1.3,
             "itrs": 500, "tolf": 1e-8, "tolx": 1e-8, "dlt": 20, "eul": true},
  "seedlings": [
    {"name": "cry1 seedling 1",
     "images": ["frames/img001.tif", "frames/img002.tif"],
     "midlines": [[[x, y], [x, y], ...], [[x, y], ...]]}
  ]
}
```

Image paths may be relative to the job file. `params` may be left out (these
are the defaults). `result.json` gives, for each seedling, `pairs` x `points`
values of `[fraction along the midline, stretch, x, y]` in `data`.
`--threads N` limits the CPU threads used.

Segmentation:

```bash
private/target/release/hq segment job.json result.json
```

```json
{
  "models": "../export",
  "data": "images.bin",
  "params": {"keep_both": true, "flp": null, "nopts": 0, "dsz": 5, "smth": 5, "npts": 151},
  "frames": [
    {"upper": {"rows": 101, "cols": 101, "offset": 0},
     "lower": {"rows": 101, "cols": 101, "offset": 10201}}
  ]
}
```

`images.bin` holds the upper images and lower masks as float64 values,
column by column; `offset` counts values, not bytes. `flp` forces a direction
[`true`: flipped], `null` compares both. `result.json` gives, per frame, the
upper result [`to_flip`, `init`, `opt`, `flp`, each with `z`, `c`, `m`, `b`,
`g`] and the lower `c` and `m`, or an `error`.

Bending [tip angle and curvature, as in `hq run`]:

```bash
private/target/release/hq bending job.json result.json
```

```json
{
  "pix_per_mm": 184.5,
  "params": {"tip_angle": true, "curvature": true, "skip_mm": 0.5,
             "length_mm": 0.5, "positive": "right", "smooth_mm": 0.1,
             "smooth_frames": 1, "points": 200},
  "seedlings": [
    {"name": "cry1 seedling 1", "exclude": false,
     "midlines": [[[x, y], [x, y], ...], [], ...]}
  ]
}
```

Midlines run from the base to the apex [HypoQuantyl's order], in pixels; an
empty list marks a frame without one. `params` may be left out [defaults].
`result.json` gives `tip_angle` and `tip_angle_relative` [each `mean`, `sem`,
`n` per frame], `curvature`, `curvature_sem` and `curvature_n` [`rows`,
`cols` and `data` column by column: a row per `distance_mm`, a column per
frame], and the same per seedling; NaN is written as `null`, which
`jsondecode` reads back as NaN. In MATLAB, `hqBendingRust.m` does all of
this [see "Bending in HypoQuantyl.m" above].

## Development

```bash
cd rust
cargo test --release                      # unit and end-to-end tests
cargo run --release --example bench_track # speed at the default settings
```

The build goes to `rust/private/target`: MATLAB's `genpath` skips folders
named `private`, so the build folders do not end up on MATLAB's path.
