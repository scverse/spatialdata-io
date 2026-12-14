# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog][],
and this project adheres to [Semantic Versioning][].

Release notes for `v0.7.1` and earlier are available on the [Releases][] page.

[keep a changelog]: https://keepachangelog.com/
[semantic versioning]: https://semver.org/
[releases]: https://github.com/scverse/spatialdata-io/releases

## [Unreleased]

### Added

- `spatialdata_io` ships a `py.typed` marker, so downstream type checkers use its annotations.
- `atera` reader for 10x Genomics Atera bundles: cell-by-gene table, cell/nucleus labels and boundary
  polygons, transcripts, and morphology images, read natively via `anndata`'s zarr IO.
- `write_atera_cell_feature_matrix`: writes the table of a `SpatialData` object (as read by `atera`) to a
  `cell_feature_matrix.zarr.zip` in the layout of the public Atera bundles (Zarr v2, `.zattrs` manifest,
  categorical groups, CSR/CSC `X`); reading a bundle with `atera` and writing it back reproduces the file's
  tree, dtypes, values and attrs. `X` is streamed in row blocks, so lazy tables are never materialised.
  An existing output file is only replaced with `overwrite=True`, and a `barcode`/`feature_id` column that
  disagrees with `obs_names`/`var_names` triggers a warning.
  `atera` keeps categorical colors and the manifest's clusterings/annotations in `table.uns` for this.
- `atera_to_parquet` converter: writes an Atera bundle's `transcripts.zarr.zip` to a `proseg`-compatible
  `transcripts.parquet` (readable via `proseg --xenium`), streaming one spatial tile at a time.
- `xenium` reads pre-1.3.0 (XOA < 1.3.0) and CSV-only bundles: when the parquet files and
  `cells.zarr.zip` are absent, the table, boundaries, and transcripts are read from the `cells.csv`,
  `cell_boundaries.csv`, `nucleus_boundaries.csv` and `transcripts.csv` outputs (`.gz` or plain),
  and the raster cell/nucleus labels are reconstructed by rasterizing the boundary polygons. The
  cell feature matrix falls back to a `cell_feature_matrix/` MatrixMarket directory or
  `cell_feature_matrix.tar.gz` when `cell_feature_matrix.h5` is missing.

### Changed

- Adopted the current `cookiecutter-scverse` template: `hatch`-managed test environments, `uv`-based CI and
  documentation builds, `mypy` type checking of `src` and `tests`, `biome`/`pyproject-fmt`/`zizmor` pre-commit hooks,
  and Dependabot updates.

### Removed

- Support for Python 3.11.
