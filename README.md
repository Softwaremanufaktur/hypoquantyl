# HypoQuantyl
An image processing and analysis tool for automated, high-throughput
measurements of hypocotyl growth kinematics.

**Refer to the publication resulting from this study:** <br />
[Separate sites of action for cry1 and phot1 blue-light receptors in the
Arabidopsis hypocotyl](https://www.cell.com/current-biology/fulltext/S0960-9822(24)01562-8)

![Summary Figure](misc/summary_figure_small.jpg) <br /><br />

#### Growth Kinematics
Growth kinematics describes the spatial distribution of growth along a surface.
In plants, this refers to the rate of elongation of cells along different
regions of the stem. Historically, this has been measured using external
markers along the stem's length. **HypoQuantyl** achieves this by tracking
distinct texture patches along the midline of the hypocotyl over time. These
patches, or 'elements,' represent stem segments, and their expansion allows
the software to calculate growth rates expressed as the Relative Elemental
Growth Rate (REGR).

#### Machine Learning-Based Segmentation
HypoQuantyl provides an automated and robust segmentation process for each
frame in a time series of images and is capable of handling multiple well-
separated seedlings per image. The machine learning-based segmentation pipeline
generates contours of the upper hypocotyl, resolves cotyledon overlap, and
identifies and splits the contour at the hypocotyl-cotyledon junction. The
system is self-correcting, ensuring reliable results. From the contour, it
generates a midline used to compute REGR.

#### High-Throughput Capabilities
The automated nature of the processing and segmentation pipeline allows
deployment on distributed computing servers provided by
[HTCondor](https://htcondor.org/). Using these servers, we have analyzed over
23,000 individual images in a high-throughput manner.

---

### Getting Started
#### **System Recommendations**:
  - This software was optimized for **Linux operating systems** and has been
   tested on **MacOS**. We have not yet tested on **Windows**. There may be
   some places that do not handle the differences in file path conventions
   *(using '/' in Linux/Mac vs '<br />' in Windows*).

  - If running with `parallel` flag (`par = 1`), I recommend a machine with
  **>12 CPU cores** to ensure stability.

  - **8+ GB RAM** minimum, and **24+ GB** if using `parallel` flag.
    With `par = 1`, the number of workers is capped by free RAM: set `wmem`
    (estimated GB per worker) and `cfrac` (largest share of CPU cores) in
    `hypoquantyl_parameters_script.m`. Raise `wmem` if workers run out of
    memory.
  - To measure `wmem` for your images, see
    [Measuring RAM per parallel worker](#measuring-ram-per-parallel-worker).

- **MATLAB Version**: <br />
  This tool was developed on Matlab **R2018a** to **R2022b**. Versions
  slightly earlier and later should work fine but are not guaranteed.

#### **MATLAB Toolboxes**:
  - [Curve Fitting Toolbox](https://www.mathworks.com/products/curvefitting.html)
  - [Global Optimization Toolbox](https://www.mathworks.com/products/global-optimization.html)
  - [Image Processing Toolbox](https://www.mathworks.com/products/image-processing.html)
  - [Mapping Toolbox](https://www.mathworks.com/products/mapping.html)
  - [Sensor Fusion and Tracking Toolbox](https://www.mathworks.com/products/sensor-fusion-and-tracking.html)
  - [Signal Processing Toolbox](https://www.mathworks.com/products/signal.html)
  - [Statistics and Machine Learning Toolbox](https://www.mathworks.com/products/statistics.html)
  - [Symbolic Math Toolbox](https://www.mathworks.com/products/symbolic.html)
  - [Wavelet Toolbox](https://www.mathworks.com/products/wavelet.html)

  (Optional) if you run pipeline with `parallel` flag (`par = 1`).
  - [Parallel Computing Toolbox](https://www.mathworks.com/products/parallel-computing.html)

  - Install the required MATLAB toolboxes listed above. **Verify** your
  toolboxes using using the following Matlab console command:
   ```matlab
   matlab.addons.installedAddons;
   ```

#### Download Neural Net Models
- Download the `HQ.mat` file from our lab's [Dryad data repository](http://datadryad.org/stash/share/Vh8MaMvB8jRan1BAWxIqm1qiKayizm4Hr056hgtR2MI).
This contains neural net models, PCA eigenvectors, helper functions, and
constants required to run this program *[64 MB]*.

#### Download Sample Image Datasets
- Download example image stacks from the same [Dryad repository](http://datadryad.org/stash/share/Vh8MaMvB8jRan1BAWxIqm1qiKayizm4Hr056hgtR2MI).
  See below in **Pipeline Overview** for details about filename conventions.

     - The sample data are time-lapse image stacks of the following:
        - [`single_seedling.zip`] Single *cry1* mutant seedling grown for 8 h in darkness *[96 MB]*
        - [`multiple_seedling.zip`] Five *wt* seedlings grown for 6 h in blue light, after an initial 2 h in darkness *[20 MB]*

       **`single_seedling.zip`** <br />
       ![Alt Text](misc/single_dark_cry1_small.png) <br />

       <br /><br />

       **`multiple_seedling.zip`** <br />
       ![Alt Text](misc/multiple_blue_col0_small.png)

     - Place image stacks and `HQ.mat` into the **same directory**. Make sure
       this code repository is in a separate directory.

       ```bash
       mkdir analysis_folder;

       mv single_seedling.zip analysis_folder;
       mv multiple_seedling.zip analysis_folder;
       mv HQ.mat analysis_folder;

       cd analysis_folder;

       unzip single_seedling.zip
       unzip multiple_seedling.zip
       ```
#### Clone this repository:

       git clone https://github.com/jbustamante35/hypoquantyl.git

   - Add `hypoquantyl` to your MATLAB path **(with subfolders)**
     - **NOTE!** remember to remove the `./.git` subfolder to avoid messy paths

### Running HypoQuantyl
1. Open [*hypoquantyl_script.m*](./hypoquantyl_script.m) in the matlab editor.

   ```matlab
   edit hypoquantyl_script;
   ```

2. In the script, set general options as needed: <br />
  **(1)** [`tset `] Sample image stack to analyze  <br />
  **(2)** [`vrb  `] Verbosity <br />
  **(3)** [`sav  `] Save results into .mat files <br />
  **(4)** [`par  `] Run with  parallelization [see above on *System Requirements*],  <br />
  **(5)** [`odir `] File path to output directory <br />
  **(6)** [`edate`] Date of analysis <br />

   `hypoquantyl_script.m`
   ```matlab
   %% HypoQuantyl Parmeters Script

   % 1) Select sample data to run. Uncomment as needed.
   tset = 'single'; % [single_seedling.zip]   1 cry1 mutant grown for 8h in darkness
   % tset = 'multiple'; % [multiple_seedling.zip] 5 wt seedlings grown for 2h in darkness then 6h blue light

   % 2) File path to where you downloaded and unzipped the sample images
   % path_to_data = '/home/username/Downloads/testimages';

   % 3) General options
   vrb   = 1;     % Verbosity [ 0 none | 1 verbose ]
   sav   = 1;     % Save results into .mat files
   par   = 0;     % Use parallel processing [0 | 1]
   odir  = pwd;   % Directory path to store results [default pwd]

   % Advanced parameters are below, but not recommended to toggle unless you know
   % how they are implemented in this pipeline
   ```

3. Run `HypoQuantyl.m` in the Matlab console!

   - A testing script is provided in
   [tests/hypoquantyl_testing_script.m](tests/hypoquantyl_testing_script.m).

   Or simply run:

   ```matlab
   HQ = HypoQuantyl;
   ```

4. Analysis of Results **[to-do]**
   - Results are stored in the location set as the output directory (`odir`).
   - To see them, open [show_results.m](show_results.m) in MATLAB and press
     **Run** (see [Viewing results](#viewing-results)).


#### NOTE ABOUT PERFORMANCE
   Runtimes may vary drastically depending on processing power, total CPU
   threads, and use of the parallel processing parameter.

   On our ***CENT OS RHEL 7*** Linux server with an ***Intel Xeon Silver
   4210R*** CPU of **40 cores**, analyzing a single seedling for 96 frames
   takes about **10 min**.

   On a conventional personal laptop with **8 cores** and no use of parallel
   processing, a single seedling may take over **5 hours**.

#### Measuring RAM per parallel worker
When running with `par = 1`, HypoQuantyl starts as many workers as fit in
the free RAM, based on `wmem` (estimated GB per worker) in
`hypoquantyl_parameters_script.m`: (free RAM − 1 GB) ÷ `wmem`, at most `cfrac`
of the CPU cores. The 1 GB is kept back for the main MATLAB session and the
system. On macOS, free RAM is counted like Activity Monitor does, so memory
used for cached files counts as free. Closing other programs before a run
gives more workers. A short test,
[tests/measureWorkerMemory.m](tests/measureWorkerMemory.m), measures the right
value for your images. It runs one frame of segmentation and one frame pair of
tracking on a single worker and reports the peak memory. It takes a few
minutes and works on Linux, macOS and Windows.

The value depends on the image size and on `HQ.mat`, not on what the images
show. Re-run the test when either changes.

**One-click way (recommended):**
1. In MATLAB, open [run_memory_test.m](run_memory_test.m) from the
   HypoQuantyl folder (double-click it in the **Current Folder** panel, or use
   **Open**).
2. Press the green **Run** button in the toolbar.
3. Choose the folder with the image frames, then the `HQ.mat` file.
4. Wait a few minutes. A window then shows the recommended `wmem` and asks
   whether to write it into `hypoquantyl_parameters_script.m`. Click **Yes**
   and you're done.

It sets up the MATLAB path itself and remembers the folders you picked for the
next run. The full report is in the Command Window (see step 3 below for how to
read it), and all numbers are left in the variable `R`.

**Typing the commands instead:**

1. **Tell MATLAB where the code is.** In the **Command Window** (the panel
   with the `>>` prompt), type the following with your own path and press
   Enter. MATLAB forgets this when it closes, so repeat it after a restart.

   ```matlab
   addpath(genpath('/Users/yourname/Documents/hypoquantyl'));
   ```

   On Windows, paths look like `'C:\Users\yourname\Documents\hypoquantyl'`.

2. **Start the test.** Type, again with your own paths:

   ```matlab
   R = measureWorkerMemory('images', '/Users/yourname/Documents/analysis_folder', ...
       'hq', '/Users/yourname/Documents/analysis_folder/HQ.mat');
   ```

   - `images`: the folder with the image frames. The test searches its
     subfolders and uses the first folder that holds at least two images. To
     test a specific dataset, point it straight at the folder that contains
     the `.TIF` files.
   - `hq`: the full path to `HQ.mat`.

   MATLAB shows **Busy** in the bottom-left corner while the test runs. Any
   open parallel pool is closed first, so the test worker runs alone.

3. **Read the result.** When the test finishes, the Command Window shows
   something like this (example numbers):

   ```
   Peak overall:          1.55 GB

   Recommended wmem:      1.9 GB [peak + 20%]
   With this wmem, this machine would start 6 workers [14.2 GB free now, 8 cores].

   Set in hypoquantyl_parameters_script.m:
       wmem = 1.9;
   ```

   - **Recommended wmem** is the worker's peak memory plus a 20% safety
     margin.
   - On **macOS** there is no exact peak, so memory is checked several times
     a second and very short spikes can be missed. The 20% margin covers
     this. Linux and Windows report the exact peak.
   - All numbers are also returned in `R`.

4. **Use the number.** Open `hypoquantyl_parameters_script.m` (double-click it
   in the **Current Folder** panel), change the line `wmem = 2;` to the
   recommended value, and save. From then on, parallel runs start as many
   workers as fit in memory.

**Common messages:**
- *"Compiled ba_interp2_c not found…"*: a fast helper is not compiled for
  this computer (likely on Apple Silicon Macs or Windows). The test still
  works, but the full pipeline will run slower there. See
  [Compiling the fast interpolation helper](#compiling-the-fast-interpolation-helper).
- *"Image folder not found"* or *"No folder with at least two images"*: the
  path is wrong. On a Mac, right-click the folder in Finder, hold the Option
  key, choose **Copy … as Pathname**, and paste it between the quotes.

#### Compiling the fast interpolation helper
Tracking samples images with `ba_interp2`. Its fast compiled version ships for
Linux and Intel Macs only. On other computers, such as Apple Silicon Macs and
Windows, MATLAB's much slower `interp2` is used instead, and MATLAB shows an
orange *"Warning: Compiled ba_interp2_c not found…"* in the Command Window the
first time tracking runs. `interp2` also handles image borders slightly
differently, so compiling the helper makes results match those on Linux.

To check whether it is there, run `compile_mex.m` (below): it says so and
stops if nothing needs doing. With HypoQuantyl on the MATLAB path, typing
`exist('ba_interp2_c')` in the Command Window also works: `3` means it is there,
`0` means it is missing.

**One-click way:** open [compile_mex.m](compile_mex.m) in MATLAB and press
**Run**. It checks whether the fast version already works, checks for a C++
compiler (and explains how to install a free one if missing), then builds
`helpers/compiled/ba_interp2_c.<ext>` and tests it. Share the built file, for
example by committing it to the repository, so others with the same kind of
computer do not need to compile it.

#### Profiling a run
To find out where the time goes, open [run_profile.m](run_profile.m) in MATLAB
and press **Run**. It asks for the sample data zip (`single_seedling.zip`) and
`HQ.mat`, unzips the data into a `profiling` folder in the HypoQuantyl folder
(not tracked by git), keeps only the first 10 frames, and runs HypoQuantyl on
them without parallel workers under the MATLAB profiler. This can take 30 to 60
minutes or more on a laptop. Your own `hypoquantyl_parameters_script.m` is not
changed: the run uses a copy in the `profiling` folder.

The report is saved as `profiling/profile_report.zip` and opens in the Profiler
window. Click the **Self Time** column header to see which functions take the
most time.

#### Viewing results
HypoQuantyl saves its results as `.mat` files in the output directory
(`odir`), one folder per step: `output/<date>/segmentation`, `remapping` and
`tracking`. Opening a `.mat` file in MATLAB only loads its variables into the
**Workspace** panel; no window opens. The variables are nested data, not
tables or pictures.

To see the result, open [show_results.m](show_results.m) in MATLAB and press
**Run**, then choose the tracking file (`<date>_tracking_<experiment>_<N>genotypes.mat`
in the `tracking` folder). A figure shows the mean velocity (left) and mean
REGR (right) along the hypocotyl over time: the same plot as the Analysis
section of [tests/hypoquantyl_testing_script.m](tests/hypoquantyl_testing_script.m).
The plot is also saved as a PNG image next to the `.mat` file.

#### Faster tracking with Rust (experimental)
HypoQuantyl is being rewritten in Rust, part by part, to run faster and,
once finished, without MATLAB. Tracking is done: it uses all CPU cores and
needs neither the Parallel Computing Toolbox nor the Global Optimization
Toolbox. Its results are close to MATLAB's but not identical.

1. Install Rust once from [rustup.rs](https://rustup.rs).
2. In MATLAB, open [build_rust.m](build_rust.m) and press **Run**.
3. Set `rust = 1;` in `hypoquantyl_parameters_script.m`.

Segmentation in Rust is also ported but not yet checked on real data: it
needs the models written once by [export_for_rust.m](export_for_rust.m), then
[compare_rust_segmentation.m](compare_rust_segmentation.m) and `rustseg = 1;`.

Details, the status of the rewrite and how to compare with MATLAB:
[rust/README.md](rust/README.md).

#### Undoing changes made by the one-click scripts
The one-click scripts (`run_memory_test.m`, `compile_mex.m`,
`run_profile.m`, `show_results.m`) add HypoQuantyl to the MATLAB search path only while they run
and put the path back as it was when they finish. They change nothing else in
MATLAB or on the computer, except for the following, each of which can be
undone:

| What | Made by | How to undo |
|---|---|---|
| `helpers/compiled/ba_interp2_c.<ext>` (the built helper) | `compile_mex.m` | Delete the file. HypoQuantyl goes back to the slower `interp2`. |
| MATLAB's choice of C++ compiler (only if `compile_mex.m` printed *"Selected … as MATLAB's C++ compiler"*) | `compile_mex.m` | In the Command Window: `delete(fullfile(prefdir, ['mex_C++_' computer('arch') '.xml']))`. MATLAB picks a compiler again the next time one is needed. To choose a different one instead: `mex -setup C++`. |
| Apple's compiler tools (installed by hand) | you, following `compile_mex.m` | Usually best left installed: other tools, such as `git`, use them. To remove them, in Terminal: `sudo rm -rf /Library/Developer/CommandLineTools` |
| Remembered folders and files in the dialogs | `run_memory_test.m`, `run_profile.m`, `show_results.m` | In the Command Window: `rmpref('HypoQuantyl')` |
| `<file>_velocity_regr.png` next to a tracking result | `show_results.m` | Delete the image. |
| The `wmem` value in `hypoquantyl_parameters_script.m` (only if you clicked **Yes**) | `run_memory_test.m` | Set `wmem` back to `2`, or restore the file with git. |
| The `profiling` folder (sample data copy and report) | `run_profile.m` | Delete the folder. |
| The built Rust tool (`rust/private`) | `build_rust.m` | Delete the folder `rust/private`, and set `rust = 0;` and `rustseg = 0;`. Rust itself is removed with `rustup self uninstall` in Terminal. |
| The model export (`rust/export`) | `export_for_rust.m` | Delete the folder `rust/export`, and set `rustseg = 0;`. |

---

### Pipeline Overview:
1. **Input**: High-resolution time-lapse image sequence of *A. thaliana*
   hypocotyls.
   - Image resolution must clearly capture natural textures along the
     seedling.
   - Growth between frames should not exceed 20 pixels for accurate tracking.\*
   - **Filename convention**: *condition_genotype_tframe.TIF*
     - **Example**: `blue_cry1_t020.TIF` refers to the 20th frame of a *cry1*
        mutant under blue light conditions.
   - **Directory structure**:
     - `condition/genotype/imagestacks/imageframes/`
     - **Example**:
     `.../multiple/dark/cry1/230220_dark_cry1/dark_cry1_t001.TIF`

    ##### **Sample Movie** <br />

   ![Animated GIF](misc/tlapse_multiple.gif) <br /><br /><br />


2. **Image Processing**: Grayscale thresholding and basic object detection to
prepare the seedlings for segmentation.
   - Hypocotyls are isolated and split into upper and lower regions. \**

   ![Image](misc/preprocess/preprocessing.png) <br /><br /><br />

**[to-do]** finish pipeline descriptions

4. **Segmentation Pipeline**: A 3-stage machine learning pipeline generates the
   midline used to measure growth kinematics.
   - **S-Phase**: A 'seeding' phase where a convolutional neural network (CNN)
     initializes the grayscale image with reference frames.
   - **C-Cycle**: A recursive feed-forward neural network loop that predicts
     'Contour' points based on the S-Phase reference frames and image data.
   - **R-Cycle**: A refinement loop that evaluates the output through a
     minimization function. The 'grade' is the probability that the output is
     within bounds of the ground truth dataset. If the threshold isn't met,
     the process is retried with adjustments.

6. **REGR Measurements**: Calculates the Relative Elemental Growth Rate (REGR) -
   - Expressed as a %/hour to describe how 'elements' moved away from the top
     or apex of the seedling.

\* *20 pixels is the threshold used for our purposes, but the actual limit may be higher.* <br />
\** *The segmentation pipeline processes only the upper region; lower regions are segmented using basic grayscale thresholding.*

---

### Authors
**Julian Bustamante**, PhD Researcher (<jbustamante@wisc.edu>) <br />
University of Wisconsin - Madison, Department of Botany

**Nathan Miller**, Senior Scientist (<ndmill@gmail.com>) <br />
University of Wisconsin - Madison, Department of Botany

#### Acknowledgements
**Guosheng Wu**: Generated the original image dataset used to train early
machine learning models.

#### License
MIT license can be found in the [LICENSE](./LICENSE) file.

