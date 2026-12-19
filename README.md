# hq: hypocotyl growth and bending on whole plates

`hq` analyses photos of a whole plate with many seedlings, taken over time
[e.g. one photo per hour]. It finds each hypocotyl as a bright thin line,
numbers the seedlings, follows them through the frames and measures:

- **velocity and REGR along the hypocotyl** [KymoRod-like]: marks on the
  hypocotyl are matched between frames `window_hours` apart, which gives how
  fast each point moves away from the apex; the slope of that velocity is the
  relative elemental growth rate [REGR, % / h]. The measurement adapts to
  each seedling: fast growers are compared over fewer hours and searched
  further, and its steadiness is judged relative to its speed, so slow and
  fast growers [e.g. long thin and short wide seedlings] work with the same
  settings. Each midline ends at the root-shoot junction [the seed coat, or
  where the line gets thinner], so only the hypocotyl is measured;
- **tip angle and curvature** over time;
- **fitted curves** for each seedling and each group of seedlings [e.g. a
  genotype]: HypoQuantyl's growth curve through the velocity, and a
  sigmoid through the tip angle.

It is one program, written in Rust: no MATLAB, no Python, no trained models.

## Building

Once, install Rust from <https://rustup.rs> [on a Mac: the command shown
there, in Terminal]. Then, in the folder of this repository:

```bash
cargo build --release
```

The program is `target/release/hq`. To call it as `hq` from any folder:

```bash
cargo install --path .
```

## Running

```bash
hq init plate.toml      # a settings file with every setting and its default
# edit plate.toml: [data] images = the folder with the photos,
#                  [detection] pix_per_mm = the image scale
hq run plate.toml
```

Relative paths in `plate.toml` are relative to the file. The results go to
a subfolder of `output` named after the image folder [default
`hq_plate_output`, next to `plate.toml`]: images in `.../sarah/tiff_Doro`
give `hq_plate_output/tiff_Doro`. A 24-frame
series of 3727 x 3062 photos takes about 30 s on 4 cores.

The scale [`pix_per_mm`] matters for every number in mm: measure it on a
ruler in the photos [the test series has none; 30 is an estimate].

## Picking seedlings and groups

1. Run once with `select`, `exclude` and `groups` empty. `overview.png`
   shows the first and last frame with every seedling found and its
   number: red is analysed, orange is left out automatically [the reason is
   in `seedlings.csv`], grey is left out by `select` / `exclude`. A
   seedling not found in that frame is drawn dashed, with its midline from
   the nearest frame it was found in, so every number shows in both.
2. Then pick seedlings by number and run again:
   - `select = [3, 4, 5, 7, 15, 45]`: only these;
   - `exclude = [12, 30]`: all but these;
   - groups, e.g. one per genotype on the plate:

     ```toml
     [groups]
     Col-0 = [3, 4, 5, 7]
     phot1 = [15, 45, 46]
     ```

   Seedlings picked with `select` or in a group are analysed even when
   they would be left out automatically. Seedlings in no group are
   analysed as usual [and get their own fits].

The numbers stay the same as long as the images and the `[detection]` and
`[tracking]` settings stay the same: rows from the top, left to right in a
row.

## The fitted curves

- **Growth curve** [HypoQuantyl's], through the velocity v [mm / h] at
  distance x [mm] from the apex:
  `v(x) = vmax (1 + exp(-k (x - x0)))^(-1/n)`. vmax is the velocity below
  the growth zone; the slope of the curve is the REGR. Reported: vmax, k,
  x0, n, the largest REGR and where it is, the end of the growth zone
  [where v reaches 95 % of vmax], R².
- **Bending curve**, through the tip angle [degrees] over time t [hours]:
  `angle(t) = start + amplitude / (1 + exp(-(t - t_half) / width))`.
  Reported: start and end angle, amplitude, t_half [time of half the
  bending], width, the steepest bending rate [amplitude / (4 width),
  degrees / h], the time from 10 % to 90 % of the bending [4.39 width],
  R².

Each analysed seedling gets both fits [`fits.csv`, and a figure per
seedling in `fits/` to check them]. Each group gets a fit through its mean
curve, and the mean and standard error of its seedlings' fits
[`groups.csv`, `group_<name>.png`].

Two things to know:

- The velocity is measured from about 0.7 mm below the detected tip [the
  matching needs a window around each point]. HypoQuantyl held the fitted
  velocity at the apex near 0; on these photos that forces the curve down
  where nothing is measured and fits worse, so by default there is no such
  limit [`fit.apex_fraction = 1`]. The REGR peak is reported within the
  measured distances; when it sits at the first one [0.67 mm], the growth
  zone starts closer to the apex than can be measured.
- The bending is assumed to happen while recording [t_half between the
  first and last frame]. A seedling that does not bend gets a poor R²;
  check R² before using the parameters.

## The cut-offs

All are settings in `plate.toml`:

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
| `detection.cut_root` | true | end each midline at the root-shoot junction [seed coat, or where the line gets thinner] |
| `tracking.max_shift_px` | 20 | largest move of a midline between frames |
| `tracking.min_frames` | 0.5 | a seedling must be found in this fraction of the frames |
| `growth.window_hours` | 4 | time between the frames compared [at most: fast growers use less, see `seedlings.csv`] |
| `growth.max_mm` | 12 | how far down from the apex |
| `fit.apex_fraction` | 1 | largest fitted velocity at the apex, x vmax [1: no limit] |

A seedling is also left out automatically when it has too few frames, too
few matched marks, no growth at the base, or an unsteady velocity.

`extend_apex` is off because, on the test series, it often ran on into the
cotyledons: tip angles and REGR got noisier. Strongly bent tops [~90°] are
then cut at the bend.

## Bending

- **Tip angle**: the direction of the straight part below the apical hook,
  from `skip_mm` [0.5] to `skip_mm + length_mm` [1.0] mm along the midline
  from the apex, in degrees from straight up; positive when the hypocotyl
  leans to the `positive` side of the image [`"right"` or `"left"`: set it
  to the side of the light]. `tip_angle_relative.csv` is the bending since
  each seedling's first frame.
- **Curvature**: how fast the direction turns along the midline, in
  degrees per mm, at each distance from the apex and in each frame;
  positive when, going up towards the apex, the hypocotyl turns to the
  `positive` side. The hook shows as a strong curvature at the top.

## Output

All tables are CSV [comma-separated, a dot for decimals; NaN: no value].
Excel with German settings expects semicolons and decimal commas, so a
double-click puts each row in one cell: use Excel's text import instead
[Data > From Text/CSV; on a Mac File > Import], with comma as separator
and dot as decimal separator.

| file | content |
|---|---|
| `overview.png` | first and last frame, numbered midlines |
| `previews/` | every frame with its midlines [`previews = true`] |
| `seedlings.csv` | number, group, used or not and why, frames found, apex position, hours between the frames compared for its growth |
| `lengths.csv` | midline length [mm] per seedling and frame |
| `velocity.csv`, `regr.csv`, `growth.png` | velocity [mm / h] and REGR [% / h] against the distance from the apex: mean, sem, n, each seedling |
| `regr_map.csv`, `regr_map.png` | mean REGR over time and distance |
| `tip_angle.csv`, `tip_angle_relative.csv`, `tip_angle.png` | tip angle per frame: mean, sem, n, each seedling |
| `curvature.csv`, `curvature_sem.csv`, `curvature.png` | mean curvature over distance and time |
| `fits.csv` | the fitted parameters of each analysed seedling |
| `velocity_fit.csv`, `regr_fit.csv`, `tip_angle_fit.csv` | the fitted curves of each seedling and group |
| `fits/seedling_<n>.png` | each seedling's velocity and tip angle with its fits |
| `groups.csv` | per group: the fit of its mean curve, and the mean and sem of its seedlings' fits |
| `groups_velocity.csv`, `groups_regr.csv`, `groups_tip_angle.csv` | per group: mean, sem, n and fit |
| `group_<name>.png` | per group: velocity, REGR and tip angle with the fits |
| `results.json` | the settings and every number above |
| `midlines.json` | every seedling's midline per frame [x, y pixels, base to apex] |

## Development

```bash
cargo test --release
```

## Origin

`hq` grew out of a Rust port of [HypoQuantyl](https://github.com/jbustamante35/hypoquantyl)
by Julian Bustamante [MIT license, see LICENSE], which measures growth
kinematics from images of single seedlings. The growth curve and the REGR
follow HypoQuantyl's. The port of the original MATLAB pipeline is on the
`rust` branch.

HypoQuantyl was used in: [Separate sites of action for cry1 and phot1
blue-light receptors in the Arabidopsis hypocotyl](https://www.cell.com/current-biology/fulltext/S0960-9822(24)01562-8),
Current Biology [2024].
