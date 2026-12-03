import sys
from pathlib import Path

import geopandas
import numpy as np
import pytest
from click.testing import CliRunner
from shapely.geometry import MultiPolygon, box
from spatialdata import SpatialData

from spatialdata_io.__main__ import cli
from spatialdata_io._constants._constants import MerscopeKeys
from spatialdata_io.readers.merscope import (
    _dask_image_load_merscope,
    _get_reader,
    _rioxarray_load_merscope,
    merscope,
)


@pytest.fixture
def broken_rioxarray(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Shadow `rioxarray` with a module that can be found but not imported.

    This is what a `rioxarray` installation with a broken `rasterio` looks like.
    """
    (tmp_path / "rioxarray.py").write_text("raise ModuleNotFoundError(\"No module named 'rasterio'\")\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "rioxarray", raising=False)


def test_get_reader_honours_an_explicit_backend() -> None:
    assert _get_reader("rioxarray") is _rioxarray_load_merscope
    assert _get_reader("dask_image") is _dask_image_load_merscope


@pytest.mark.usefixtures("broken_rioxarray")
def test_get_reader_falls_back_when_rioxarray_cannot_be_imported() -> None:
    """A `rioxarray` that is installed but raises on import must not select the rioxarray backend."""
    assert _get_reader(None) is _dask_image_load_merscope


@pytest.fixture
def merscope_region(tmp_path: Path) -> Path:
    region = tmp_path / "region"
    images = region / MerscopeKeys.IMAGES_DIR
    images.mkdir(parents=True)
    np.savetxt(images / MerscopeKeys.TRANSFORMATION_FILE, np.eye(3))
    boundaries = geopandas.GeoDataFrame(
        {
            MerscopeKeys.Z_INDEX: [0, 3],
            MerscopeKeys.METADATA_CELL_KEY: ["cell1", "cell1"],
            "boundary": [MultiPolygon([box(0, 0, 1, 1)]), MultiPolygon([box(2, 3, 5, 7)])],
        },
        geometry="boundary",
    )
    boundaries.to_parquet(region / MerscopeKeys.BOUNDARIES_FILE)
    return region


def test_merscope_polygon_z_layer(merscope_region: Path) -> None:
    default = merscope(merscope_region, transcripts=False, cells_table=False, mosaic_images=False)
    selected = merscope(merscope_region, transcripts=False, cells_table=False, mosaic_images=False, polygon_z_layer=3)
    assert next(iter(default.shapes.values())).geometry.area.tolist() == [1.0]
    assert next(iter(selected.shapes.values())).geometry.area.tolist() == [12.0]


def test_merscope_missing_polygon_z_layer(merscope_region: Path) -> None:
    with pytest.raises(ValueError, match="No cell boundaries for polygon z-layer 7"):
        merscope(merscope_region, transcripts=False, cells_table=False, mosaic_images=False, polygon_z_layer=7)


def test_merscope_cli_polygon_z_layer(
    merscope_region: Path, runner: CliRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "region.zarr"
    written_areas = []

    def check_output(sdata: SpatialData, path: str) -> None:
        assert Path(path) == output
        written_areas.extend(next(iter(sdata.shapes.values())).geometry.area.tolist())

    monkeypatch.setattr(SpatialData, "write", check_output)
    result = runner.invoke(
        cli,
        [
            "merscope",
            "-i",
            str(merscope_region),
            "-o",
            str(output),
            "--polygon-z-layer",
            "3",
            "--transcripts",
            "false",
            "--cells-table",
            "false",
            "--mosaic-images",
            "false",
        ],
    )
    assert result.exit_code == 0, result.exception
    assert written_areas == [12.0]
