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
| Segmentation | `segmentFullHypocotyl.m` and models in `HQ.mat` | later |
| Remapping, reading experiments, saving results | `HypoQuantyl.m` | later |

Tracking was done first because it takes most of the run time, and it does
not need the trained models from `HQ.mat`.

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
   few minutes. Run it again after each update of HypoQuantyl.
3. **Switch tracking to Rust**: in `hypoquantyl_parameters_script.m`, set
   `rust = 1;` and run HypoQuantyl as usual.

Tracking and the velocity/REGR step then run in the compiled tool, using all
CPU cores. It needs neither
the Parallel Computing Toolbox nor the Global Optimization Toolbox, and each
extra core costs almost no memory (threads share it, unlike MATLAB workers).

To undo: set `rust = 0;`. To remove the tool, delete the folder
`rust/private`.

### Comparing with MATLAB

1. Run HypoQuantyl with `rust = 0;`, then with `rust = 1;`, on the same data.
2. Compare the "FINISHED TRACKING! [... hrs]" times in the Command Window.
3. Open both tracking result files with `show_results.m` and compare the
   velocity and REGR plots.

## Command line

The tool can also run on its own:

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

## Development

```bash
cd rust
cargo test --release                      # unit and end-to-end tests
cargo run --release --example bench_track # speed at the default settings
```

The build goes to `rust/private/target`: MATLAB's `genpath` skips folders
named `private`, so the build folders do not end up on MATLAB's path.
