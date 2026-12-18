//! `hq`: HypoQuantyl command-line tool.

use anyhow::{bail, Context, Result};
use hypoquantyl::io::{read_job, run_job};
use hypoquantyl::segment::{read_segment_job, run_segment_job};
use std::path::PathBuf;
use std::time::Instant;

const USAGE: &str = "\
HypoQuantyl in Rust [work in progress]

Usage:
  hq run <settings.toml> [--threads N]
      The whole analysis without MATLAB: find the seedlings in the frames,
      segment, track, and average velocity and REGR. Writes a plot, CSV
      tables and results.json/.bin for each genotype [see the settings].
  hq init [settings.toml]
      Write a settings file with every setting and its default
      [default name: hq.toml].
  hq track <job.json> <result.json> [--threads N]
      Track midline points through all frames of each seedling in the job.
      --threads N   use N threads [default: all cores]
  hq segment <job.json> <result.json> [--threads N]
      Segment the upper and lower hypocotyl of every frame in the job, with
      the models export_for_rust.m wrote.
  hq plate <plate.toml> [--threads N]
      Hypocotyls on a whole plate photographed over time [no models
      needed]: finds and numbers every seedling, tracks it, and measures
      growth [velocity, REGR] and bending. Writes overview.png [numbered
      midlines], CSV tables, figures and results.json [see the settings].
  hq plate init [plate.toml]
      Write a plate settings file with every setting and its default
      [default name: plate.toml].
  hq bending <job.json> <result.json>
      Tip angle and curvature of each seedling from its midlines [the
      [bending] part of hq run, for MATLAB].
  hq --version
";

fn main() {
    if let Err(e) = run() {
        eprintln!("Error: {e:#}");
        std::process::exit(1);
    }
}

fn run() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("run") => run_all(&args[1..]),
        Some("init") => init(&args[1..]),
        Some("track") => track(&args[1..]),
        Some("segment") => segment(&args[1..]),
        Some("bending") => bending(&args[1..]),
        Some("plate") => plate(&args[1..]),
        Some("--version") | Some("-V") => {
            println!("hq {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        Some("help") | Some("--help") | Some("-h") | None => {
            print!("{USAGE}");
            Ok(())
        }
        Some(other) => bail!("unknown command '{other}'\n\n{USAGE}"),
    }
}

fn plate(args: &[String]) -> Result<()> {
    use hypoquantyl::plate::{output::write_all, run, PlateConfig, TEMPLATE};
    if args.first().map(String::as_str) == Some("init") {
        let path = args.get(1).map_or("plate.toml", String::as_str);
        if std::path::Path::new(path).exists() {
            bail!("{path} exists already; not overwritten");
        }
        std::fs::write(path, TEMPLATE).with_context(|| format!("could not write {path}"))?;
        println!(
            "Wrote {path}: set [data] images and [detection] pix_per_mm, then run hq plate {path}"
        );
        return Ok(());
    }
    let mut file = None;
    let mut threads = 0usize;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--threads" => {
                threads = args
                    .get(i + 1)
                    .and_then(|v| v.parse().ok())
                    .context("--threads needs a number")?;
                i += 1;
            }
            a if file.is_none() => file = Some(a.to_string()),
            a => bail!("unexpected argument '{a}'\n\n{USAGE}"),
        }
        i += 1;
    }
    let Some(file) = file else {
        bail!("plate needs a settings file [hq plate init writes one]\n\n{USAGE}")
    };
    if threads > 0 {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build_global()
            .ok();
    }
    let t = Instant::now();
    let cfg = PlateConfig::load(std::path::Path::new(&file))?;
    let d = &cfg.detection;
    println!(
        "hq plate: {:.2} pixels / mm, {} h per frame; ridge {} / {} percentile, contrast >= {} x median, apex extension {}",
        d.pix_per_mm,
        cfg.data.hours_per_frame,
        d.ridge_percentile,
        d.ridge_low_percentile,
        d.min_contrast,
        if d.extend_apex { format!("on [{}]", d.extend_threshold) } else { "off".into() }
    );
    println!(
        "Growth: {} | Bending: tip angle {} | curvature {} | select {:?} exclude {:?}",
        if cfg.growth.regr { "on" } else { "off" },
        if cfg.bending.tip_angle { "on" } else { "off" },
        if cfg.bending.curvature { "on" } else { "off" },
        cfg.data.select,
        cfg.data.exclude
    );
    let r = run(&cfg, &|s| println!("{s}"))?;
    let dir = write_all(&cfg, &r)?;
    println!(
        "Done in {:.1} s: results in {}",
        t.elapsed().as_secs_f64(),
        dir.display()
    );
    Ok(())
}

fn bending(args: &[String]) -> Result<()> {
    use hypoquantyl::bending::{analyse, job_output, BendingJob};
    let [job, out] = args else {
        bail!("bending needs a job file and a result file\n\n{USAGE}")
    };
    let t = Instant::now();
    let txt = std::fs::read_to_string(job).with_context(|| format!("could not read {job}"))?;
    let j: BendingJob =
        serde_json::from_str(&txt).with_context(|| format!("{job} is not a bending job"))?;
    let mids: Vec<Vec<Vec<[f64; 2]>>> = j.seedlings.iter().map(|s| s.midlines.clone()).collect();
    let avg: Vec<bool> = j.seedlings.iter().map(|s| !s.exclude).collect();
    let b = analyse(&mids, &avg, &j.params, j.pix_per_mm)?;
    std::fs::write(out, serde_json::to_string(&job_output(&j, &b))?)
        .with_context(|| format!("could not write {out}"))?;
    eprintln!(
        "hq bending: {} seedling(s) in {:.2} s",
        j.seedlings.len(),
        t.elapsed().as_secs_f64()
    );
    Ok(())
}

fn init(args: &[String]) -> Result<()> {
    let path = PathBuf::from(args.first().map_or("hq.toml", String::as_str));
    if path.exists() {
        bail!("{} exists already: not overwritten", path.display());
    }
    std::fs::write(&path, hypoquantyl::config::TEMPLATE)
        .with_context(|| format!("could not write {}", path.display()))?;
    println!(
        "Wrote {}: set data.images to your image folder, then run
  hq run {}",
        path.display(),
        path.display()
    );
    Ok(())
}

fn run_all(args: &[String]) -> Result<()> {
    use hypoquantyl::config::Config;
    use hypoquantyl::pipeline::{find_genotypes, image_folder, Pipeline, Steps};
    let tall = Instant::now();
    let mut files = Vec::new();
    let mut threads = 0usize;
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--threads" => {
                let v = it.next().context("--threads needs a number")?;
                threads = v
                    .parse()
                    .with_context(|| format!("'{v}' is not a number of threads"))?;
            }
            _ if a.starts_with("--") => bail!("unknown option '{a}'"),
            _ => files.push(PathBuf::from(a)),
        }
    }
    let [cfg_path] = files.as_slice() else {
        bail!("run needs one settings file [hq init writes one]\n\n{USAGE}")
    };
    if threads > 0 {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build_global()?;
    }
    let sep = "=".repeat(78);
    let mut steps = Steps::default();

    let t = Instant::now();
    let cfg = Config::load(cfg_path)?;
    let dir = image_folder(&cfg)?;
    let gens = find_genotypes(&dir, &cfg.data.extension)?;
    println!("{sep}\nHypoQuantyl [hq {}]", env!("CARGO_PKG_VERSION"));
    println!("Settings: {}", cfg_path.display());
    println!("Images:   {}", dir.display());
    println!("Output:   {}", cfg.data.output.display());
    let onoff = |b: bool| if b { "on" } else { "off" };
    println!(
        "Bending:  tip angle {} | curvature {}",
        onoff(cfg.bending.tip_angle),
        onoff(cfg.bending.curvature)
    );
    println!(
        "Genotypes: {} | {} threads",
        gens.iter()
            .map(|g| format!("{} [{} frames]", g.name, g.frames.len()))
            .collect::<Vec<_>>()
            .join(", "),
        rayon::current_num_threads()
    );
    steps.add("Parameters", t);

    let t = Instant::now();
    let log = |l: &str| println!("{l}");
    let pipe = Pipeline::new(&cfg, &log)?;
    steps.add("Loading models", t);
    println!("{sep}");

    let mut nfail = 0;
    for g in &gens {
        let r = pipe.run_genotype(g, &mut steps);
        let t = Instant::now();
        let out = hypoquantyl::output::write_genotype(&cfg, &r, &steps);
        steps.add("Writing results", t);
        match (&r.error, out) {
            (_, Err(e)) => {
                nfail += 1;
                eprintln!("| {} | could not write the results: {e:#}", g.name);
            }
            (Some(e), Ok(d)) => {
                nfail += 1;
                eprintln!(
                    "| {} | stopped: {e}\n| {} | what there is went to {}",
                    g.name,
                    g.name,
                    d.display()
                );
            }
            (None, Ok(d)) => println!(
                "| {} | averaged seedling(s) {:?} -> {}",
                g.name,
                r.averaged,
                d.display()
            ),
        }
    }

    let total = tall.elapsed().as_secs_f64();
    println!("{sep}\nRun time");
    for (n, s) in &steps.0 {
        println!("  {n:<28} {s:>8.1} s");
    }
    println!("  {:<28} {:>8.1} s\n{sep}", "Total", total);
    if nfail > 0 {
        bail!(
            "{nfail} of {} genotype(s) did not finish [see above]",
            gens.len()
        );
    }
    Ok(())
}

/// Job file, result file and --threads [which sets up the thread pool].
fn files_and_threads(cmd: &str, args: &[String]) -> Result<(PathBuf, PathBuf)> {
    let mut files = Vec::new();
    let mut threads = 0usize;
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--threads" => {
                let v = it.next().context("--threads needs a number")?;
                threads = v
                    .parse()
                    .with_context(|| format!("'{v}' is not a number of threads"))?;
            }
            _ if a.starts_with("--") => bail!("unknown option '{a}'"),
            _ => files.push(PathBuf::from(a)),
        }
    }
    let [job_path, out_path] = files.as_slice() else {
        bail!("{cmd} needs a job file and a result file\n\n{USAGE}")
    };
    if threads > 0 {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build_global()?;
    }
    Ok((job_path.clone(), out_path.clone()))
}

fn segment(args: &[String]) -> Result<()> {
    let (job_path, out_path) = files_and_threads("segment", args)?;
    let job = read_segment_job(&job_path)?;
    let t0 = Instant::now();
    println!(
        "Segmenting {} frame(s) | {} threads",
        job.frames.len(),
        rayon::current_num_threads()
    );
    let out = run_segment_job(&job, &|line| println!("{line}"))?;
    std::fs::write(&out_path, serde_json::to_string(&out)?)
        .with_context(|| format!("could not write {}", out_path.display()))?;
    let nup = out
        .frames
        .iter()
        .filter(|f| f.upper.error.is_some())
        .count();
    let nlo = out
        .frames
        .iter()
        .filter(|f| f.lower.error.is_some())
        .count();
    println!(
        "Done in {:.1} s [{} upper and {} lower failed] -> {}",
        t0.elapsed().as_secs_f64(),
        nup,
        nlo,
        out_path.display()
    );
    Ok(())
}

fn track(args: &[String]) -> Result<()> {
    let (job_path, out_path) = files_and_threads("track", args)?;
    let (job_path, out_path) = (&job_path, &out_path);
    let job = read_job(job_path)?;
    let t0 = Instant::now();
    println!(
        "Tracking {} seedling(s) | {} points | {} threads",
        job.seedlings.len(),
        job.params.npcts,
        rayon::current_num_threads()
    );
    let out = run_job(&job, &|line| println!("{line}"));

    let txt = serde_json::to_string(&out)?;
    std::fs::write(out_path, txt)
        .with_context(|| format!("could not write {}", out_path.display()))?;
    let nfail = out.seedlings.iter().filter(|s| s.error.is_some()).count();
    for s in out.seedlings.iter().filter(|s| s.error.is_some()) {
        eprintln!(
            "Seedling '{}' failed: {}",
            s.name,
            s.error.as_deref().unwrap_or("")
        );
    }
    println!(
        "Done in {:.1} s [{} failed] -> {}",
        t0.elapsed().as_secs_f64(),
        nfail,
        out_path.display()
    );
    Ok(())
}
