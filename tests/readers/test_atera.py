import math
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
import pytest
import zarr
from anndata.io import write_elem
from scipy.sparse import csr_matrix
from spatialdata import get_extent, match_table_to_element, read_zarr
from spatialdata.models import get_table_keys
from spatialdata.transformations import get_transformation
from tests._utils import skip_if_below_python_version
from xarray import DataTree

from spatialdata_io._constants._constants import AteraKeys
from spatialdata_io.readers import _atera_common as common
from spatialdata_io.readers._atera_common import _read_transcript_tile, _tile_row_ranges
from spatialdata_io.readers.atera import _get_table, atera, read_table_for_cells, read_table_for_genes, read_var

# Atera `cell_id`s are large packed integers, unrelated to the `1..n_obs` values in the `cell_labels` raster.
CELL_IDS = [4_320_252_178, 4_975_876_403, 5_016_677_209, 5_217_424_078]


def _write_transcripts(path: Path, tile_sizes: dict[str, int]) -> None:
    """Write a minimal ``transcripts.zarr.zip``, with each tile's transcripts split between two genes."""
    store = zarr.storage.ZipStore(path / AteraKeys.TRANSCRIPTS_FILE, mode="w")
    try:
        grid = zarr.open_group(store, mode="w", zarr_format=2).create_group(str(AteraKeys.GRID_GROUP))
        for tile_key, n in tile_sizes.items():
            tile = grid.create_group(tile_key)
            half = n // 2
            tile.create_array(str(AteraKeys.TRANSCRIPTS_LOCATION), data=np.zeros((n, 3), dtype=np.float32))
            tile.create_array(
                str(AteraKeys.TRANSCRIPTS_GENE_OFFSET), data=np.array([[0, half], [half, n]], dtype=np.uint32)
            )
            tile.create_array(str(AteraKeys.CELL_ID), data=np.zeros((n, 2), dtype=np.uint32))
            tile.create_array(str(AteraKeys.TRANSCRIPTS_OVERLAPS_NUCLEUS), data=np.zeros((n, 1), dtype=np.uint8))
            tile.create_array(str(AteraKeys.TRANSCRIPTS_QUALITY_SCORE), data=np.zeros((n, 1), dtype=np.float32))
    finally:
        store.close()


@pytest.fixture
def atera_path(tmp_path: Path) -> Path:
    n = len(CELL_IDS)
    obs = pd.DataFrame(
        {
            str(AteraKeys.CELL_ID): np.array(CELL_IDS, dtype=np.uint64),
            str(AteraKeys.CENTROID_X): np.arange(n, dtype=np.float32),
            str(AteraKeys.CENTROID_Y): np.arange(n, dtype=np.float32),
        },
        index=pd.Index([f"c{i}" for i in range(n)], dtype=object, name="barcode"),
    )
    var = pd.DataFrame(
        {
            str(AteraKeys.FEATURE_NAME): ["GENE_A", "GENE_B"],
            str(AteraKeys.VAR_FILTERED): [False, False],
            str(AteraKeys.VAR_HIGHLY_VARIABLE): [False, False],
            str(AteraKeys.VAR_FEATURE_TYPE): ["Gene Expression", "Gene Expression"],
            str(AteraKeys.VAR_GENOME): ["g", "g"],
        },
        index=pd.Index(["ID_A", "ID_B"], dtype=object, name=str(AteraKeys.FEATURE_ID)),
    )
    x = csr_matrix(np.arange(n * 2, dtype=np.float32).reshape(n, 2))
    for file in (AteraKeys.CELL_FEATURE_MATRIX_FILE, AteraKeys.CSC_CELL_FEATURE_MATRIX_FILE):
        store = zarr.storage.ZipStore(tmp_path / file, mode="w")
        try:
            group = zarr.open_group(store, mode="w", zarr_format=2)
            write_elem(group, str(AteraKeys.X_GROUP), x)
            write_elem(group, str(AteraKeys.OBS_GROUP), obs)
            write_elem(group, str(AteraKeys.VAR_GROUP), var)
            # Real bundles also list the index (`barcode`/`feature_id`) in `column-order`, so it comes back from
            # `read_elem` as both the index and a column.
            for key, df in ((AteraKeys.OBS_GROUP, obs), (AteraKeys.VAR_GROUP, var)):
                elem = group[str(key)]
                elem.attrs["column-order"] = [str(df.index.name), *cast("list[str]", elem.attrs["column-order"])]
        finally:
            store.close()
    return tmp_path


def test_cell_labels_table_uses_label_id(atera_path: Path) -> None:
    table, _ = _get_table(atera_path, region="cell_labels")

    region, _, instance_key = get_table_keys(table)
    assert region == "cell_labels"
    assert instance_key == "label_id"
    # the `cell_labels` raster is numbered 1..n_obs by row position
    assert table.obs["label_id"].tolist() == [1, 2, 3, 4]
    assert table.obs["cell_id"].tolist() == CELL_IDS
    # genes detected per cell, read from the CSR `indptr` (cell 0 only has a zero in its first column)
    assert table.obs["n_genes"].tolist() == [1, 2, 2, 2]


def test_cell_boundaries_table_uses_cell_id(atera_path: Path) -> None:
    table, _ = _get_table(atera_path, region="cell_boundaries")

    assert get_table_keys(table) == ("cell_boundaries", "region", "cell_id")


def test_read_table_for_cells_keeps_original_label_ids(atera_path: Path) -> None:
    table = read_table_for_cells(atera_path, cell_ids=[CELL_IDS[2], CELL_IDS[0]])

    assert get_table_keys(table) == ("cell_labels", "region", "label_id")
    assert table.obs["cell_id"].tolist() == [CELL_IDS[2], CELL_IDS[0]]
    assert table.obs["label_id"].tolist() == [3, 1]


def test_read_table_for_genes_uses_label_id(atera_path: Path) -> None:
    table = read_table_for_genes(atera_path, "GENE_B")

    assert get_table_keys(table) == ("cell_labels", "region", "label_id")
    assert table.obs["label_id"].tolist() == [1, 2, 3, 4]


@pytest.mark.parametrize("table", ["_get_table", "read_table_for_cells", "read_table_for_genes"])
def test_table_obs_and_var_are_writable(atera_path: Path, table: str) -> None:
    # `read_elem` gives the index (`barcode`/`feature_id`) as `str` and the same-named column as `object`, which
    # `anndata` refuses to write because `pd.Series.equals` compares dtypes.
    if table == "_get_table":
        adata = _get_table(atera_path)[0]
    elif table == "read_table_for_cells":
        adata = read_table_for_cells(atera_path, cell_ids=CELL_IDS[:2])
    else:
        adata = read_table_for_genes(atera_path, "GENE_B")

    for name, df in (("obs", adata.obs), ("var", adata.var)):
        write_elem(zarr.open_group(zarr.storage.MemoryStore(), mode="w", zarr_format=2), name, df)


@pytest.mark.parametrize("table", ["_get_table", "read_table_for_cells", "read_table_for_genes"])
def test_table_obs_index_does_not_shadow_the_barcode_column(atera_path: Path, table: str) -> None:
    # spatialdata's table joins call `obs.reset_index()` (spatialdata 0.8.0 _core/query/relational_query.py:259),
    # which fails with "cannot insert barcode, already exists" when the index carries the column's name
    if table == "_get_table":
        adata = _get_table(atera_path)[0]
    elif table == "read_table_for_cells":
        adata = read_table_for_cells(atera_path, cell_ids=CELL_IDS[:2])
    else:
        adata = read_table_for_genes(atera_path, "GENE_B")

    assert adata.obs.index.name is None
    assert adata.obs["barcode"].tolist() == adata.obs_names.tolist()
    cast(pd.DataFrame, adata.obs).reset_index()


def test_read_var_is_writable(atera_path: Path) -> None:
    write_elem(zarr.open_group(zarr.storage.MemoryStore(), mode="w", zarr_format=2), "var", read_var(atera_path))


def test_tile_row_ranges() -> None:
    assert _tile_row_ranges(10, 4) == [(0, 4), (4, 8), (8, 10)]
    assert _tile_row_ranges(8, 4) == [(0, 4), (4, 8)]
    assert _tile_row_ranges(0, 4) == [(0, 0)]  # an empty tile keeps one (empty) partition


def test_sorted_tile_keys_uses_tile_coordinates() -> None:
    group = zarr.open_group(zarr.storage.MemoryStore(), mode="w", zarr_format=2)
    for key in ["10,0", "2,1", "2,0", "0,10", "0,2"]:
        group.create_group(key)
    # integer order, not text order ("10,0" would sort before "2,0" as text)
    assert common._sorted_tile_keys(group) == ["0,2", "0,10", "2,0", "2,1", "10,0"]


def test_chunked_tile_reads_match_whole_tile(tmp_path: Path) -> None:
    _write_transcripts(tmp_path, {"0,0": 7})
    feature_names = ["GENE_A", "GENE_B"]
    whole = _read_transcript_tile(tmp_path, "0,0", feature_names)
    # GENE_A owns rows 0-2 and GENE_B rows 3-6, so the 2-row chunks straddle the gene boundary.
    parts = [_read_transcript_tile(tmp_path, "0,0", feature_names, a, b) for a, b in _tile_row_ranges(7, 2)]

    assert pd.concat(parts, ignore_index=True).equals(whole)
    assert whole["feature_name"].tolist() == ["GENE_A"] * 3 + ["GENE_B"] * 4


def test_points_partitions_are_bounded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write_transcripts(tmp_path, {"0,0": 7, "0,1": 0})
    monkeypatch.setattr(common, "_tile_row_ranges", lambda n: _tile_row_ranges(n, 3))
    points = common._get_points(tmp_path, pixel_size=1.0, feature_names=["GENE_A", "GENE_B"])

    assert points.npartitions == 4  # tile 0,0 -> 3 chunks (3+3+1), tile 0,1 -> 1 empty partition
    assert len(points) == 7


def test_morphology_images_use_embedded_pyramid(tmp_path: Path) -> None:
    import tifffile

    rng = np.random.default_rng(0)
    full = rng.integers(0, 255, (2, 64, 96), dtype=np.uint8)
    for idx, name in enumerate(["dapi", "vim"]):
        with tifffile.TiffWriter(tmp_path / f"ch{idx:04d}_{name}.ome.tif", ome=True) as tif:
            levels = [full[:, :: 2**i, :: 2**i] for i in range(3)]
            tif.write(
                levels[0],
                tile=(16, 16),
                subifds=len(levels) - 1,
                metadata={"axes": "CYX", "Channel": {"Name": ["dapi", "vim"]}},
            )
            for level in levels[1:]:
                tif.write(level, tile=(16, 16), subfiletype=1)

    image = cast(
        DataTree,
        common._get_morphology_images(tmp_path, image_models_kwargs={"chunks": (1, 32, 32), "scale_factors": [2, 2]}),
    )
    assert list(image.children) == ["scale0", "scale1", "scale2"]
    assert [image[k]["image"].shape for k in image.children] == [(2, 64, 96), (2, 32, 48), (2, 16, 24)]
    # The lowest level is read from the stored pyramid, not downsampled from `scale0`.
    np.testing.assert_array_equal(np.asarray(image["scale2"]["image"])[0], full[0, ::4, ::4])


def _write_strings_with_unpadded_trailing_chunk(path: Path, n: int, chunk: int) -> zarr.Group:
    """Write ``n`` strings in chunks of ``chunk``, storing the trailing chunk unpadded (as some Atera bundles do)."""
    import numcodecs

    group = zarr.open_group(path, mode="w", zarr_format=2)
    values = np.array([f"b{i}" for i in range(n)], dtype=object)
    group.create_array("strings", shape=(n,), chunks=(chunk,), dtype=str, compressors=None)[:] = values
    last = (n - 1) // chunk
    (path / "strings" / str(last)).write_bytes(numcodecs.VLenUTF8().encode(values[last * chunk :]))
    return group


@pytest.mark.parametrize("n", [7, 8, 2])
def test_ragged_vlen_chunk_decode_reads_unpadded_trailing_chunk(tmp_path: Path, n: int) -> None:
    group = _write_strings_with_unpadded_trailing_chunk(tmp_path / "data.zarr", n=n, chunk=3)
    with pytest.raises(ValueError, match="cannot reshape"):
        common._get_array(group, "strings")[:]
    with common._patched_ragged_vlen_chunk_decode(group):
        np.testing.assert_array_equal(common._get_array(group, "strings")[:], [f"b{i}" for i in range(n)])


def test_ragged_vlen_chunk_decode_rejects_other_short_chunks(tmp_path: Path) -> None:
    import numcodecs

    path = tmp_path / "data.zarr"
    group = _write_strings_with_unpadded_trailing_chunk(path, n=8, chunk=3)
    # a damaged non-trailing string chunk with the trailing chunk's size
    (path / "strings" / "0").write_bytes(numcodecs.VLenUTF8().encode(np.array(["x", "y"], dtype=object)))
    # a damaged numeric chunk
    group.create_array("numbers", data=np.arange(6), chunks=(3,), compressors=None)
    (path / "numbers" / "0").write_bytes(np.array([7]).tobytes())
    with common._patched_ragged_vlen_chunk_decode(group):
        with pytest.raises(ValueError, match="could not broadcast"):
            common._get_array(group, "strings")[:]
        with pytest.raises(ValueError, match="cannot reshape"):
            common._get_array(group, "numbers")[:]


def test_ragged_vlen_chunk_decode_rejects_single_string_middle_chunk(tmp_path: Path) -> None:
    # With a 1-string trailing chunk, a damaged 1-string middle chunk passes the size check and would be
    # broadcast by numpy over its selection without an error, unless the patch pads it.
    import numcodecs

    path = tmp_path / "data.zarr"
    group = _write_strings_with_unpadded_trailing_chunk(path, n=7, chunk=3)
    # a damaged non-trailing chunk left with a single string, the trailing chunk's size
    (path / "strings" / "0").write_bytes(numcodecs.VLenUTF8().encode(np.array(["x"], dtype=object)))
    with common._patched_ragged_vlen_chunk_decode(group):
        np.testing.assert_array_equal(common._get_array(group, "strings")[6:], ["b6"])
        with pytest.raises(ValueError, match="could not broadcast"):
            common._get_array(group, "strings")[:]


# --------------------------------------------------------------------------------------------------
# atera() on the real tiny Atera dataset
# --------------------------------------------------------------------------------------------------

# See https://github.com/scverse/spatialdata-io/blob/main/.github/workflows/prepare_test_data.yaml for instructions on
# how to download and place the data on disk
ATERA_DATASETS = ["tiny_atera_dataset_outs"]


@skip_if_below_python_version()
@pytest.mark.parametrize(
    "dataset,transcripts,expected",
    [
        ("tiny_atera_dataset_outs", False, "{'y': (0, 151), 'x': (0, 151)}"),
        ("tiny_atera_dataset_outs", True, "{'y': (0, 151), 'x': (0, 151), 'z': (2, 14)}"),
    ],
)
def test_example_data_data_extent(dataset: str, transcripts: bool, expected: str) -> None:
    f = Path("./data") / dataset
    assert f.is_dir()
    sdata = atera(f, transcripts=transcripts)

    extent = get_extent(sdata, exact=False)
    extent = {ax: (math.floor(extent[ax][0]), math.ceil(extent[ax][1])) for ax in extent}
    assert str(extent) == expected


@skip_if_below_python_version()
@pytest.mark.parametrize("dataset", ATERA_DATASETS)
def test_example_data_index_integrity(dataset: str) -> None:
    f = Path("./data") / dataset
    assert f.is_dir()
    sdata = atera(f, transcripts=True, morphology_3d_images=True)

    # fmt: off
    # test elements
    assert sdata["morphology"].coords["c"].values.tolist() == ["DAPI", "ATP1A1/CD45/E-Cadherin", "18S", "alphaSMA/Vimentin"]
    assert sdata["morphology"].sel(c="DAPI", y=88.5, x=32.5).data.compute() == 29340
    assert sdata["morphology"].sel(c="ATP1A1/CD45/E-Cadherin", y=127.5, x=76.5).data.compute() == 13348
    assert sdata["morphology_3d"]["scale0"]["image"].sel(c="dapi_3d", z=2.5, y=123.5, x=87.5).data.compute() == 23345
    assert sdata["cell_labels"]["scale0"]["image"].sel(y=1.5, x=124.5).data.compute() == 4
    assert sdata["cell_labels"]["scale0"]["image"].sel(y=79.5, x=103.5).data.compute() == 11
    assert sdata["nucleus_labels"]["scale0"]["image"].sel(y=6.5, x=125.5).data.compute() == 5
    assert sdata["nucleus_labels"]["scale0"]["image"].sel(y=76.5, x=101.5).data.compute() == 12
    transcripts = sdata["transcripts"].compute()
    assert len(transcripts) == 1023
    assert np.allclose(transcripts.loc[[0, 500, 1022]]["x"], [2.828125, 16.171875, 26.8125])
    assert transcripts.loc[[0, 500, 1022]]["feature_name"].tolist() == ["ATOX1", "GNLY", "NegControlProbe_00009"]
    assert transcripts.loc[[0, 500, 1022]]["cell_id"].tolist() == [7561650953, -1, 5217424078]
    assert sdata["cell_boundaries"].index.name == "cell_id"
    assert np.isclose(sdata["cell_boundaries"].loc[4975876403].geometry.centroid.x, 6.769028842953114)
    # every nucleus belongs to a cell (one cell has two nuclei)
    assert len(sdata["nucleus_boundaries"]) == 14
    assert set(sdata["nucleus_boundaries"]["cell_id"]) == set(sdata["cell_boundaries"].index)
    assert np.array_equal(sdata["table"].X[:3].compute().indices[:3], [0, 2, 3])
    # fmt: on

    # test table annotation
    table = sdata["table"]
    assert get_table_keys(table) == ("cell_labels", "region", "label_id")
    assert table.shape == (13, 132)
    assert table.obs["label_id"].tolist() == list(range(1, 14))
    assert table.obs["cell_id"][:3].tolist() == CELL_IDS[:3]
    assert set(table.obs["cell_id"]) == set(sdata["cell_boundaries"].index)


@skip_if_below_python_version()
@pytest.mark.parametrize("dataset", ATERA_DATASETS)
def test_example_data_matches_raw_files(dataset: str) -> None:
    # New with respect to the Xenium tests, which have no equivalent check.
    # Cross-check the reader against values decoded here directly from the zarr stores, through paths the reader
    # does not use (e.g. the transcripts' genes via their codewords rather than the per-gene row ranges)
    f = Path("./data") / dataset
    assert f.is_dir()
    sdata = atera(f, transcripts=True)

    def open_zip(name: str) -> zarr.Group:
        return zarr.open_group(zarr.storage.ZipStore(f / name, read_only=True), mode="r")

    cells = open_zip("cells.zarr.zip")
    transcripts = open_zip("transcripts.zarr.zip")
    gene_names = np.array(transcripts.attrs["gene_names"])
    codeword_gene_mapping = np.array(transcripts.attrs["codeword_gene_mapping"])
    codeword_identity = np.asarray(common._get_array(transcripts, "grid/0,0/codeword_identity")[...]).ravel()

    # the labels are the masks as stored, numbered 1..n_cells
    cell_mask = np.asarray(common._get_array(cells, "masks/1")[...])
    nucleus_mask = np.asarray(common._get_array(cells, "masks/0")[...])
    np.testing.assert_array_equal(sdata["cell_labels"]["scale0"]["image"].data.compute(), cell_mask)
    np.testing.assert_array_equal(sdata["nucleus_labels"]["scale0"]["image"].data.compute(), nucleus_mask)
    np.testing.assert_array_equal(np.unique(cell_mask[cell_mask > 0]), np.arange(1, 14))

    # the table rows follow the order of the cells in cells.zarr.zip
    raw_cell_id = np.asarray(common._get_array(cells, "cell_id")[...]).astype(np.int64)
    np.testing.assert_array_equal(sdata["table"].obs["cell_id"], raw_cell_id[:, 0] + (raw_cell_id[:, 1] << 32))

    # the genes follow the same order in the table and in the transcripts
    assert sdata["table"].var["feature_name"].tolist() == gene_names.tolist()

    # every transcript gets the gene of its codeword
    feature_name = sdata["transcripts"]["feature_name"].compute().astype(str).to_numpy()
    np.testing.assert_array_equal(feature_name, gene_names[codeword_gene_mapping[codeword_identity]])


@skip_if_below_python_version()
@pytest.mark.parametrize("dataset", ATERA_DATASETS)
def test_example_data_pixel_size_from_transformations(dataset: str) -> None:
    # microns per pixel, as given by `pixel_size` in the dataset's experiment.spatial
    pixel_size = 0.21192053
    f = Path("./data") / dataset
    assert f.is_dir()
    sdata = atera(f)
    assert "pixel_size" not in sdata.attrs
    # taken from the shapes' scale, and the same as in experiment.spatial
    assert np.isclose(common._get_sdata_pixel_size(sdata, f), pixel_size)

    # the readers that add to `sdata` use it for the same microns-to-pixels scale as `atera()`
    common.read_cell_boundaries(sdata, f, shapes_key="cell_boundaries_level_0", mask_index=1)
    assert get_transformation(sdata["cell_boundaries_level_0"]) == get_transformation(sdata["cell_boundaries"])
    # the gridded polygons are quantized to 1/255 of each cell's bounding box
    np.testing.assert_allclose(
        sdata["cell_boundaries_level_0"].geometry.centroid.x, sdata["cell_boundaries"].geometry.centroid.x, atol=0.02
    )
    common.read_transcripts_for_genes(sdata, f, "ATOX1")
    assert get_transformation(sdata["transcripts_subset"]) == get_transformation(sdata["cell_boundaries"])
    transcripts = atera(f, transcripts=True)["transcripts"].compute()
    np.testing.assert_allclose(
        sdata["transcripts_subset"]["x"].compute(), transcripts[transcripts["feature_name"] == "ATOX1"]["x"]
    )

    assert np.isclose(common._get_sdata_pixel_size(sdata), pixel_size)

    # without points or shapes, the pixel size is read from the bundle, which then has to be passed
    sdata_images = atera(f, cells_boundaries=False, nucleus_boundaries=False)
    assert np.isclose(common._get_sdata_pixel_size(sdata_images, f), pixel_size)
    with pytest.raises(ValueError, match="Pass `path`"):
        common._get_sdata_pixel_size(sdata_images)


@skip_if_below_python_version()
@pytest.mark.parametrize("dataset", ATERA_DATASETS)
def test_example_data_match_table_to_element(dataset: str) -> None:
    f = Path("./data") / dataset
    assert f.is_dir()
    sdata = atera(f)

    matched_table = match_table_to_element(sdata, element_name="cell_labels", table_name="table")
    assert len(matched_table) == 13
    assert matched_table.obs["cell_id"][:3].tolist() == CELL_IDS[:3]

    # the table is filtered along with the elements it annotates
    queried = sdata.query.bounding_box(
        axes=("x", "y"), min_coordinate=[0, 0], max_coordinate=[75, 75], target_coordinate_system="global"
    )
    assert 0 < len(queried["table"]) < 13


@skip_if_below_python_version()
@pytest.mark.parametrize("dataset", ATERA_DATASETS)
def test_example_data_write_read(dataset: str, tmp_path: Path) -> None:
    f = Path("./data") / dataset
    assert f.is_dir()
    sdata = atera(f, transcripts=True, morphology_3d_images=True)

    sdata.write(tmp_path / "data.zarr")
    sdata_read = read_zarr(tmp_path / "data.zarr")
    assert set(sdata_read.images) == {"morphology", "morphology_3d"}
    assert set(sdata_read.labels) == {"cell_labels", "nucleus_labels"}
    assert set(sdata_read.shapes) == {"cell_boundaries", "nucleus_boundaries"}
    assert set(sdata_read.points) == {"transcripts"}
    assert sdata_read["table"].shape == sdata["table"].shape


@skip_if_below_python_version()
@pytest.mark.parametrize("dataset", ATERA_DATASETS)
def test_example_data_optional_elements(dataset: str) -> None:
    f = Path("./data") / dataset
    assert f.is_dir()
    sdata = atera(
        f,
        cells_table=False,
        cells_boundaries=False,
        nucleus_boundaries=False,
        cells_labels=False,
        nucleus_labels=False,
        morphology_images=False,
    )
    assert len(list(sdata.gen_elements())) == 0

    sdata = atera(f, cells_labels=False, nucleus_labels=False)
    # without the labels, the table annotates the cell boundaries instead
    assert get_table_keys(sdata["table"]) == ("cell_boundaries", "region", "cell_id")
