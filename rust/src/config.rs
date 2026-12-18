//! Settings of `hq run` [hq.toml].
//!
//! Replaces hypoquantyl_parameters_script.m: every setting has the default
//! of that script, so a settings file only needs the image folder. Names of
//! the tracking and kinematics settings are the script's.

use crate::bending::BendingParams;
use crate::kinematics::{KinematicsParams, Units};
use crate::tracking::TrackParams;
use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    pub data: DataConfig,
    pub preprocessing: PrepConfig,
    pub segmentation: SegConfig,
    pub tracking: TrackConfig,
    pub kinematics: KinematicsParams,
    pub bending: BendingParams,
    pub units: UnitsConfig,
    pub plot: PlotConfig,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct DataConfig {
    /// Folder of genotype folders that hold the frames, or one genotype folder
    pub images: PathBuf,
    /// Like the parameter script: the first folder in <path_to_data>/<tset>,
    /// then the first folder in that [used when `images` is empty]
    pub path_to_data: PathBuf,
    pub tset: String,
    /// Extension of the frames [any letter case]
    pub extension: String,
    /// Where results go [a folder per genotype]
    pub output: PathBuf,
    /// models.json and models.bin from export_for_rust.m [empty: the export
    /// folder this program was built with]
    pub models: PathBuf,
    /// Seedling numbers left out of the average [iex]
    pub exclude: Vec<usize>,
}

impl Default for DataConfig {
    fn default() -> Self {
        DataConfig {
            images: PathBuf::new(),
            path_to_data: PathBuf::new(),
            tset: String::new(),
            extension: "TIF".into(),
            output: PathBuf::from("hq_output"),
            models: PathBuf::new(),
            exclude: Vec::new(),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct PrepConfig {
    /// Length of the upper hypocotyl region [hlng, pixels]
    pub hypocotyl_length: f64,
    /// Smallest and largest seedling area [pixels]
    pub seedling_size: [f64; 2],
    /// Specks smaller than this are removed before placing anchor points
    pub min_speck: usize,
    /// Largest distance [pixels] of one seedling's centre between frames
    pub link_distance: f64,
    /// Margin around the seedling [mbuf, pixels]
    pub buffer: f64,
    /// Size of the hypocotyl images the models take [pixels]
    pub size: usize,
}

impl Default for PrepConfig {
    fn default() -> Self {
        PrepConfig {
            hypocotyl_length: 250.0,
            seedling_size: [5000.0, 70000.0],
            min_speck: 400,
            link_distance: 120.0,
            buffer: 20.0,
            size: 201,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct SegConfig {
    /// Direction of the upper hypocotyl: "auto" detects it frame by frame,
    /// "flipped" or "original" forces it [flp]
    pub direction: String,
    /// Fix frames segmented in the minority direction [keepBoth]
    pub fix_flips: bool,
    /// Lower hypocotyl: mask smoothing disk, smoothing span, contour points
    pub dsz: usize,
    pub smth: usize,
    pub npts: usize,
}

impl Default for SegConfig {
    fn default() -> Self {
        SegConfig {
            direction: "auto".into(),
            fix_flips: true,
            dsz: 5,
            smth: 5,
            npts: 151,
        }
    }
}

impl SegConfig {
    pub fn force_flip(&self) -> Result<Option<bool>> {
        match self.direction.to_ascii_lowercase().as_str() {
            "auto" | "" => Ok(None),
            "flipped" | "flip" => Ok(Some(true)),
            "original" => Ok(Some(false)),
            o => {
                bail!("segmentation.direction is '{o}': use \"auto\", \"flipped\" or \"original\"")
            }
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct TrackConfig {
    /// First and last frame to track [ifrm, ffrm; 0: the last frame]
    pub first_frame: usize,
    pub last_frame: usize,
    #[serde(flatten)]
    pub params: TrackParams,
}

impl Default for TrackConfig {
    fn default() -> Self {
        TrackConfig {
            first_frame: 1,
            last_frame: 0,
            params: TrackParams::default(),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct UnitsConfig {
    pub pix_per_mm: f64,
    /// Hours per frame [frm_per_hr in the parameter script]
    pub frm_per_hr: f64,
}

impl Default for UnitsConfig {
    fn default() -> Self {
        let u = Units::default();
        UnitsConfig {
            pix_per_mm: u.pix_per_mm,
            frm_per_hr: u.frm_per_hr,
        }
    }
}

impl UnitsConfig {
    pub fn units(&self) -> Units {
        Units {
            pix_per_mm: self.pix_per_mm,
            frm_per_hr: self.frm_per_hr,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct PlotConfig {
    /// Colour ranges of the velocity [mm / h] and REGR [% / h] maps
    pub velocity_range: [f64; 2],
    pub regr_range: [f64; 2],
    /// Range of the tip angle charts [degrees; [0, 0]: from the values] and
    /// colour range of the curvature map [degrees / mm]
    pub tip_angle_range: [f64; 2],
    pub curvature_range: [f64; 2],
    /// Frame to mark with a red line [fblu; 0: none]
    pub blue_light_frame: usize,
}

impl Default for PlotConfig {
    fn default() -> Self {
        PlotConfig {
            velocity_range: [0.0, 0.3],
            regr_range: [0.0, 8.0],
            tip_angle_range: [0.0, 0.0],
            curvature_range: [-100.0, 100.0],
            blue_light_frame: 0,
        }
    }
}

/// Keys of `user` that `known` lacks, as dotted paths.
pub(crate) fn unknown_keys(
    user: &toml::Table,
    known: &toml::Table,
    pre: &str,
    out: &mut Vec<String>,
) {
    for (k, v) in user {
        let path = format!("{pre}{k}");
        match known.get(k) {
            None => out.push(path),
            Some(toml::Value::Table(kt)) => {
                if let toml::Value::Table(ut) = v {
                    unknown_keys(ut, kt, &format!("{path}."), out);
                }
            }
            Some(_) => {}
        }
    }
}

impl Config {
    /// Read a settings file. Relative paths in it are relative to the file.
    pub fn load(path: &Path) -> Result<Config> {
        let txt = std::fs::read_to_string(path)
            .with_context(|| format!("could not read the settings file {}", path.display()))?;
        let mut cfg = Config::parse(&txt).with_context(|| format!("in {}", path.display()))?;
        let base = path.parent().unwrap_or(Path::new("."));
        for p in [
            &mut cfg.data.images,
            &mut cfg.data.path_to_data,
            &mut cfg.data.output,
            &mut cfg.data.models,
        ] {
            if !p.as_os_str().is_empty() && p.is_relative() {
                *p = base.join(&*p);
            }
        }
        Ok(cfg)
    }

    pub fn parse(txt: &str) -> Result<Config> {
        let user: toml::Table = txt.parse().context("not a valid settings file")?;
        // Misspelt settings would silently keep their defaults: refuse them
        let known = toml::Table::try_from(Config::default())?;
        let mut bad = Vec::new();
        unknown_keys(&user, &known, "", &mut bad);
        if !bad.is_empty() {
            bail!(
                "unknown setting(s): {} [see hq.example.toml for the names]",
                bad.join(", ")
            );
        }
        let cfg: Config = user
            .try_into()
            .context("a setting has the wrong kind of value")?;
        cfg.segmentation.force_flip()?;
        cfg.bending.check()?;
        if cfg.tracking.first_frame == 0 {
            bail!("tracking.first_frame counts from 1");
        }
        Ok(cfg)
    }

    /// The models folder: as set, else the export folder of this source tree.
    pub fn models_dir(&self) -> PathBuf {
        if self.data.models.as_os_str().is_empty() {
            Path::new(env!("CARGO_MANIFEST_DIR")).join("export")
        } else {
            self.data.models.clone()
        }
    }
}

/// The settings file `hq init` writes: every setting with its default.
pub const TEMPLATE: &str = include_str!("../hq.example.toml");

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn template_gives_the_defaults() {
        let c = Config::parse(TEMPLATE).unwrap();
        let d = Config::default();
        assert_eq!(
            toml::Table::try_from(&c).unwrap(),
            toml::Table::try_from(&d).unwrap()
        );
    }

    #[test]
    fn misspelt_settings_are_refused() {
        let e = Config::parse("[tracking]\nnpct = 30\n").unwrap_err();
        assert!(format!("{e:#}").contains("tracking.npct"));
        let c = Config::parse("[tracking]\nnpcts = 30\ndsk = 10\n").unwrap();
        assert_eq!(c.tracking.params.npcts, 30);
        assert_eq!(c.tracking.params.dsk, 10.0);
    }
}
