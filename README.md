# hq: hypocotyl growth and bending on whole plates

`hq` measures how the hypocotyls of many seedlings on one plate grow and
bend, from photos of the plate taken over time [e.g. one photo per hour].
It is a single program written in Rust: no MATLAB and no trained models.

For each seedling it gives:

- velocity and relative elemental growth rate [REGR] along the hypocotyl,
  and the fitted growth curve [vmax, k, x0, n];
- tip angle over time with a fitted bending curve, and curvature along the
  hypocotyl over time;

and the same per group of seedlings [e.g. a genotype], chosen by the
numbers `hq` shows on an overview of the plate.

Building, settings and outputs: [rust/README.md](rust/README.md).

## Origin

`hq` grew out of a Rust port of [HypoQuantyl](https://github.com/jbustamante35/hypoquantyl)
by Julian Bustamante [MIT license, see LICENSE], which measures growth
kinematics from images of single seedlings. The growth curve and the REGR
follow HypoQuantyl's. The port of the original MATLAB pipeline is on the
`rust` branch.

HypoQuantyl was used in: [Separate sites of action for cry1 and phot1
blue-light receptors in the Arabidopsis hypocotyl](https://www.cell.com/current-biology/fulltext/S0960-9822(24)01562-8),
Current Biology [2024].
