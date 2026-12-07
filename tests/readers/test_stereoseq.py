from pathlib import Path

import h5py
import numpy as np
import pytest
from anndata import AnnData
from click.testing import CliRunner
from spatialdata import read_zarr
from spatialdata.models import get_table_keys

from spatialdata_io.__main__ import stereoseq_wrapper
from spatialdata_io._constants._constants import StereoseqKeys as SK
from spatialdata_io.readers.stereoseq import stereoseq


@pytest.fixture
def stereoseq_path(tmp_path: Path) -> Path:
    for name in (SK.REGISTER, SK.TISSUECUT, SK.CELLCUT, SK.CELLCLUSTER):
        (tmp_path / name).mkdir()
    AnnData(np.array([[1]])).write_h5ad(tmp_path / SK.CELLCLUSTER / SK.CELL_CLUSTER_H5AD)

    with h5py.File(tmp_path / SK.CELLCUT / f"sample{SK.CELLBIN_GEF}", "w") as f:
        cells = f.create_group(SK.CELL_BIN)
        cells[SK.CELL_DATASET] = [[0, 7, 8, 0, 1, 1, 1, 4, 0, 0]]
        cells[SK.FEATURE_KEY] = np.array(
            [(b"feature", 0, 1, 1, 1)],
            dtype=[
                (SK.GENE_NAME, "S8"),
                (SK.OFFSET, "i4"),
                (SK.CELL_COUNT, "i4"),
                (SK.EXP_COUNT, "i4"),
                (SK.MAX_MID_COUNT, "i4"),
            ],
        )
        for name in (SK.CELL_EXON, SK.GENE_EXON, SK.CELL_EXP_EXON, SK.GENE_EXP_EXON, SK.BLOCK_INDEX, SK.BLOCK_SIZE):
            cells[name] = [0]
        cells[SK.CELL_TYPE_LIST] = [b"type"]
        cells[SK.CELL_EXP] = np.array([(0, 1)], dtype=[(SK.GENE_ID, "i4"), (SK.COUNT, "i4")])
        cells[SK.GENE_EXP] = np.array([(0, 1)], dtype=[(SK.CELL_ID, "i4"), (SK.COUNT, "i4")])
        borders = np.full((1, 32, 2), SK.PADDING_VALUE.value, dtype=np.int32)
        borders[0, :4] = [[-1, -1], [1, -1], [1, 1], [-1, 1]]
        cells[SK.CELL_BORDER] = borders

    with h5py.File(tmp_path / SK.TISSUECUT / "sample.gef", "w") as f:
        bins = f.create_group(f"{SK.GENE_EXP}/bin20")
        bins[SK.FEATURE_KEY] = np.array(
            [(b"feature", 0, 2)], dtype=[(SK.FEATURE_KEY, "S8"), (SK.OFFSET, "i4"), (SK.COUNT, "i4")]
        )
        bins[SK.EXPRESSION] = np.array(
            [(10, 30, 2), (30, 50, 3)], dtype=[(SK.COORD_X, "i4"), (SK.COORD_Y, "i4"), (SK.COUNT, "i4")]
        )
        bins[SK.EXPRESSION].attrs[SK.RESOLUTION] = 500
    return tmp_path


@pytest.mark.parametrize("bins_as_squares", [None, False, True])
def test_stereoseq_square_bin_element(stereoseq_path: Path, bins_as_squares: bool | None) -> None:
    options = {} if bins_as_squares is None else {"bins_as_squares": bins_as_squares}
    sdata = stereoseq(stereoseq_path, dataset_id="sample", **options)
    name = "bin20_genes"
    table = sdata.tables["bin20_table"]
    assert get_table_keys(table) == (name, SK.REGION_KEY.value, SK.INSTANCE_KEY.value)
    assert list(table.obs[SK.REGION_KEY]) == [name, name]
    np.testing.assert_array_equal(table.X.toarray(), [[2], [3]])

    if bins_as_squares:
        assert name not in sdata.points
        bins = sdata.shapes[name]
        assert bins.geom_type.tolist() == ["Polygon", "Polygon"]
        np.testing.assert_array_equal(bins.bounds, [[10, 30, 30, 50], [30, 50, 50, 70]])
    else:
        assert name not in sdata.shapes
        bins = sdata.points[name].compute()
        np.testing.assert_array_equal(bins[["x", "y"]], [[10, 30], [30, 50]])
    np.testing.assert_array_equal(bins.index, table.obs[SK.INSTANCE_KEY])


def test_invalid_square_bin_name(stereoseq_path: Path) -> None:
    with h5py.File(stereoseq_path / SK.TISSUECUT / "sample.gef", "r+") as f:
        f[SK.GENE_EXP].move("bin20", "unknown_size")

    assert "unknown_size_genes" in stereoseq(stereoseq_path, dataset_id="sample").points
    with pytest.raises(ValueError, match="Cannot determine the square bin size.*'unknown_size'"):
        stereoseq(stereoseq_path, dataset_id="sample", bins_as_squares=True)


def test_stereoseq_cli_squares(stereoseq_path: Path, runner: CliRunner) -> None:
    path = stereoseq_path / "squares.zarr"
    result = runner.invoke(
        stereoseq_wrapper,
        ["--input", str(stereoseq_path), "--output", str(path), "--dataset-id", "sample", "--bins-as-squares"],
        catch_exceptions=False,
    )

    assert result.exit_code == 0, result.output
    sdata = read_zarr(path)
    bins = sdata.shapes["bin20_genes"]
    np.testing.assert_array_equal(bins.bounds, [[10, 30, 30, 50], [30, 50, 50, 70]])
    np.testing.assert_array_equal(bins.index, sdata.tables["bin20_table"].obs[SK.INSTANCE_KEY])
