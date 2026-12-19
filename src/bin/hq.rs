//! `hq`: hypocotyl growth and bending on whole plates.

use anyhow::{bail, Context, Result};
use std::time::Instant;

const USAGE: &str = "\
hq: hypocotyl growth and bending on whole plates photographed over time

Usage:
  hq init [plate.toml]
      Write a settings file with every setting and its default
      [default name: plate.toml].
  hq run <plate.toml> [--threads N]
      Find and number every seedling, follow it through the frames, and
      measure velocity and REGR along the hypocotyl, the fitted growth
      curves [per seedling and per group] and the bending. Writes
      overview.png [numbered midlines], CSV tables, figures and
      results.json into the output folder [see the settings].
      --threads N   use N threads [default: all cores]
  hq --version

[hq plate ... works as before: hq plate init, hq plate <plate.toml>]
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
        Some("run") => run_plate(&args[1..]),
        Some("init") => init(&args[1..]),
        // The command's earlier name
        Some("plate") => run_plate(&args[1..]),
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

fn init(args: &[String]) -> Result<()> {
    let path = args.first().map_or("plate.toml", String::as_str);
    if std::path::Path::new(path).exists() {
        bail!("{path} exists already; not overwritten");
    }
    std::fs::write(path, hypoquantyl::plate::TEMPLATE)
        .with_context(|| format!("could not write {path}"))?;
    println!("Wrote {path}: set [data] images and [detection] pix_per_mm, then run hq run {path}");
    Ok(())
}

fn run_plate(args: &[String]) -> Result<()> {
    use hypoquantyl::plate::{output::write_all, run, PlateConfig};
    if args.first().map(String::as_str) == Some("init") {
        return init(&args[1..]);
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
        bail!("run needs a settings file [hq init writes one]\n\n{USAGE}")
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
        "hq: {:.2} pixels / mm, {} h per frame; ridge {} / {} percentile, contrast >= {} x median, apex extension {}, root cut {}",
        d.pix_per_mm,
        cfg.data.hours_per_frame,
        d.ridge_percentile,
        d.ridge_low_percentile,
        d.min_contrast,
        if d.extend_apex { format!("on [{}]", d.extend_threshold) } else { "off".into() },
        if d.cut_root { "on" } else { "off" }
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
