//! HypoQuantyl in Rust.
//!
//! A port of the MATLAB pipeline, part by part. Done so far: tracking of
//! midline points between frames (`trackingWholeCurve.m` and the functions it
//! calls). Each module names the MATLAB files it replaces.
//!
//! Results are close to MATLAB's but not bit-identical: MATLAB's
//! `patternsearch` is closed source, so the optimizer here follows its
//! documented defaults, and small differences in rounding can lead the search
//! to a slightly different end point.

pub mod bending;
pub mod config;
pub mod contour;
pub mod curve;
pub mod domain;
pub mod flipfix;
pub mod grid;
pub mod image;
pub mod io;
pub mod kinematics;
pub mod lower;
pub mod matlab;
pub mod matrix;
pub mod midline;
pub mod models;
pub mod morph;
pub mod nets;
pub mod optim;
pub mod output;
pub mod pipeline;
pub mod plate;
pub mod plot;
pub mod prep;
pub mod remap;
pub mod segment;
pub mod tiff;
pub mod tracking;
pub mod upper;
