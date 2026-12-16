//! `hq`: HypoQuantyl command-line tool.

use anyhow::{bail, Context, Result};
use hypoquantyl::io::{read_job, run_job};
use std::path::PathBuf;
use std::time::Instant;

const USAGE: &str = "\
HypoQuantyl in Rust [work in progress]

Usage:
  hq track <job.json> <result.json> [--threads N]
      Track midline points through all frames of each seedling in the job.
      --threads N   use N threads [default: all cores]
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
        Some("track") => track(&args[1..]),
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

fn track(args: &[String]) -> Result<()> {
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
        bail!("track needs a job file and a result file\n\n{USAGE}")
    };

    if threads > 0 {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build_global()?;
    }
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
