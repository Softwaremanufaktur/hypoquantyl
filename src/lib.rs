//! Hypocotyl growth and bending on whole plates, photographed over time.
//!
//! [`plate`] finds the seedlings on each photo, follows them through the
//! frames and measures velocity and REGR along the hypocotyl, the fitted
//! growth curves, and the bending [`bending`]. Grew out of the Rust port of
//! HypoQuantyl; the port of the original pipeline lives on the `rust` branch.

pub mod bending;
pub mod image;
pub mod matlab;
pub mod matrix;
pub mod optim;
pub mod plate;
pub mod plot;
pub mod tiff;
