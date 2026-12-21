# AnnData types `.X`/`.obs`/`.var` as broad unions; the assertions below intentionally rely on the concrete types.
# mypy: disable-error-code="union-attr,index,call-overload,arg-type,operator"
from __future__ import annotations

from itertools import pairwise
from pathlib import Path
from typing import Any

import anndata as ad
import dask.array as da
import numpy as np
import pandas as pd
import pytest
import zarr
from anndata.io import sparse_dataset
from anndata.tests.helpers import assert_equal
from scipy.sparse import csc_matrix, csr_matrix, isspmatrix_csr, vstack
from spatialdata import SpatialData

from spatialdata_io.readers.atera import _get_table, read_table_for_cells, read_var
from spatialdata_io.writers.atera import _csr_blocks, write_atera_cell_feature_matrix

N_OBS, N_VAR = 25, 6
CELL_IDS = (np.arange(N_OBS, dtype=np.uint64) + 4_000_000_000) * 3
COLUMN_DTYPES = {"categorical", "categorical_i16", "categorical_i32", "integer", "float", "boolean", "string"}


def _make_table(x: Any = None) -> ad.AnnData:
    rng = np.random.default_rng(0)
    counts = rng.poisson(1.0, size=(N_OBS, N_VAR)).astype(np.float32)
    obs = pd.DataFrame(
        {
            "cell_id": CELL_IDS,
            "centroid_column": rng.random(N_OBS),
            "centroid_row": rng.random(N_OBS),
            "cell_area": rng.random(N_OBS) * 100,
            "transcript_counts": counts.sum(1).astype(np.int64),
            "leiden_res_1.0": pd.Categorical(rng.integers(0, 3, N_OBS).astype(str)),
            # more than 127 categories: codes must not overflow int8
            "many": pd.Categorical([f"t{i}" for i in range(N_OBS)] * 1, categories=[f"t{i}" for i in range(200)]),
            "region": pd.Categorical(["cell_labels"] * N_OBS),
            "n_genes": (counts > 0).sum(1),
        },
        index=pd.Index([f"cell-{i}" for i in range(N_OBS)], name="barcode"),
    )
    var = pd.DataFrame(
        {
            "feature_name": [f"G{i}" for i in range(N_VAR)],
            "filtered": [False] * N_VAR,
            "highly_variable": [True, False] * (N_VAR // 2),
            "feature_type": ["Gene Expression"] * (N_VAR - 1) + ["Negative Control Probe"],
            "genome": ["hg38"] * N_VAR,
            "de_leiden_res_1.0_c0_logfc": rng.random(N_VAR).astype(np.float32),
        },
        index=pd.Index([f"ENS{i}" for i in range(N_VAR)], name="feature_id"),
    )
    table = ad.AnnData(X=csr_matrix(counts) if x is None else x(counts), obs=obs, var=var)
    table.obsm["X_umap"] = rng.random((N_OBS, 2)).astype(np.float32)
    table.obsm["spatial"] = obs[["centroid_column", "centroid_row"]].to_numpy()
    table.uns["leiden_res_1.0_colors"] = ["#ff0000", "#00ff00", "#0000ff"]
    table.uns["cell_feature_matrix_attrs"] = (
        '{"clusterings": [{"key_prefix": "leiden_res_1.0", "name": "Graph-based", "clustering_method": "Leiden",'
        ' "hyperparameters": "{}", "num_clusters": 3, "cluster_names": ["0", "1", "2"],'
        ' "cluster_prefixes": ["c0", "c1", "c2"], "diffexp": {"method": "Wilcoxon"}}]}'
    )
    return table


def _lazy(counts: np.ndarray) -> da.Array:
    blocks = [
        da.from_array(csr_matrix(counts[i : i + 7]), chunks=(7, N_VAR), asarray=False) for i in range(0, N_OBS, 7)
    ]
    return da.concatenate(blocks, axis=0)


def _open(path: Path) -> zarr.Group:
    return zarr.open_group(zarr.storage.ZipStore(path, read_only=True), mode="r")


def _validate_manifest(attrs: dict[str, Any]) -> None:
    """Hand-rolled check of the manifest's (schema 0.1) JSON structure (no `jsonschema` dependency)."""
    assert set(attrs["version"]) == {"major", "minor"}
    props = attrs["matrix_properties"]
    assert set(props) == {"num_cells", "num_features", "major_axis", "feature_types"}
    assert props["major_axis"] in ("cell", "feature")
    for key in ("obs", "var", "obsm", "varm"):
        for col in attrs.get(key, []):
            assert col["dtype"] in COLUMN_DTYPES
            assert set(col) <= {"name", "dtype", "categories", "ordered", "length"}
            if col["dtype"].startswith("categorical"):
                assert len(col["categories"]) >= 1
            if key in ("obsm", "varm"):
                assert col["length"] >= 1
    for clustering in attrs.get("clusterings", []):
        required = ("key_prefix", "clustering_method", "hyperparameters", "num_clusters", "cluster_names")
        for req in (*required, "cluster_prefixes"):
            assert req in clustering
        assert clustering["clustering_method"] in ("Leiden", "Louvain", "k-means", "Hierarchical", "Other")


def _expected_after_roundtrip(table: ad.AnnData, back: ad.AnnData) -> ad.AnnData:
    """Return `table` with the changes that writing it and reading it back makes on purpose."""
    expected = table.copy()
    obs = expected.obs
    # the obs index is also stored as a column, and read back unnamed so that it does not shadow that column
    obs["barcode"] = obs.index
    obs.index.name = None
    # the reader adds the label of each cell, counting from 1
    obs["label_id"] = np.arange(1, N_OBS + 1, dtype=np.uint32)
    # floats are stored as float32
    float32 = dict.fromkeys(["cell_area", "centroid_column", "centroid_row"], "float32")
    # cell IDs are stored as int64; the column order changes (not compared)
    expected.obs = obs[back.obs.columns].astype({"cell_id": "int64", **float32})
    # the coordinates are rebuilt from the float32 centroids
    expected.obsm["spatial"] = np.asarray(expected.obsm["spatial"], dtype=np.float32)
    # the var index is also stored as a column, and read back unnamed like the obs index
    expected.var.insert(0, "feature_id", expected.var_names)
    expected.var.index.name = None
    # strings are read back as object; the feature type and the genome become categorical
    expected.var = expected.var.astype({"feature_name": object, "feature_type": "category", "genome": "category"})
    # colors gain an alpha value and the reader adds `spatialdata_attrs` (not compared: `uns` has its own tests)
    expected.uns = dict(back.uns)
    return expected


@pytest.mark.parametrize("x_kind", ["csr", "dask", "dense"])
@pytest.mark.parametrize("chunk_size", [7, 1_000_000])
def test_roundtrip(tmp_path: Path, x_kind: str, chunk_size: int) -> None:
    make = {"csr": None, "dask": _lazy, "dense": lambda c: c}[x_kind]
    table = _make_table(make)
    path = write_atera_cell_feature_matrix(table, tmp_path, chunk_size=chunk_size, row_chunk_size=4)
    assert path == tmp_path / "cell_feature_matrix.zarr.zip"

    back, feature_names = _get_table(tmp_path, var_columns="all")
    assert feature_names == [f"G{i}" for i in range(N_VAR)]
    assert_equal(back, _expected_after_roundtrip(table, back))
    assert "de_leiden_res_1.0_c0_logfc" in read_var(tmp_path).columns
    subset = read_table_for_cells(tmp_path, cell_ids=CELL_IDS[[3, 1]])
    assert subset.obs["cell_id"].tolist() == CELL_IDS[[3, 1]].tolist()


def test_writes_from_spatialdata_and_drops_reader_only_columns(tmp_path: Path) -> None:
    # writing drops certain information that atera() recreates on the next read; here we test what is dropped
    table = _make_table()
    sdata = SpatialData(tables={"table": table})
    table.obs["label_id"] = np.arange(1, N_OBS + 1, dtype=np.uint32)
    path = write_atera_cell_feature_matrix(sdata, tmp_path / "out.zarr.zip")
    root = _open(path)
    obs_columns = root["obs"].attrs["column-order"]
    assert not {"region", "n_genes", "label_id"} & set(obs_columns)
    assert "spatial" not in root["obsm"]
    # names and order are the table's own
    assert obs_columns == ["barcode", *[c for c in table.obs.columns if c not in ("region", "n_genes", "label_id")]]


def test_layout_dtypes_and_manifest(tmp_path: Path) -> None:
    path = write_atera_cell_feature_matrix(_make_table(), tmp_path)
    root = _open(path)
    attrs = dict(root.attrs)
    _validate_manifest(attrs)

    assert attrs["version"] == {"major": 0, "minor": 1}
    assert attrs["matrix_properties"] == {
        "num_cells": N_OBS,
        "num_features": N_VAR,
        "major_axis": "cell",
        "feature_types": ["Gene Expression", "Negative Control Probe"],
    }
    assert [c["name"] for c in attrs["obs"]] == root["obs"].attrs["column-order"]
    assert [c["name"] for c in attrs["var"]] == root["var"].attrs["column-order"]
    assert attrs["obsm"] == [{"name": "X_umap", "dtype": "float", "length": 2}]
    assert attrs["clusterings"][0]["key_prefix"] == "leiden_res_1.0"

    assert set(root.keys()) == {"X", "obs", "var", "obsm"}  # nothing beyond what the table has

    x = root["X"]
    assert x.attrs["encoding-type"] == "csr_matrix" and x.attrs["shape"] == [N_OBS, N_VAR]
    assert (x["data"].dtype, x["indices"].dtype, x["indptr"].dtype) == (np.int32, np.int64, np.int64)
    assert x["indptr"].shape == (N_OBS + 1,)

    obs = root["obs"]
    expected = {
        "cell_id": np.int64,
        "cell_area": np.float32,
        "transcript_counts": np.int64,
        "centroid_column": np.float32,
    }
    for name, dtype in expected.items():
        assert obs[name].dtype == dtype, name
    assert obs["barcode"].shape == (N_OBS,)
    assert obs.attrs["_index"] == "barcode"
    # categoricals are groups of codes/color/categories
    assert set(obs["leiden_res_1.0"].keys()) == {"codes", "color", "categories"}
    assert obs["leiden_res_1.0"]["color"].dtype == np.int32
    assert set(obs["many"].keys()) == {"codes", "categories"}  # no colors in `uns`, none invented
    assert obs["leiden_res_1.0"]["codes"].dtype == np.int8
    assert obs["many"]["codes"].dtype == np.int16
    manifest_dtypes = {c["name"]: c["dtype"] for c in attrs["obs"]}
    assert manifest_dtypes["leiden_res_1.0"] == "categorical" and manifest_dtypes["many"] == "categorical_i16"
    # colors are packed 0xRRGGBBAA, taken from `uns[f"{column}_colors"]`
    assert [int(c) & 0xFFFFFFFF for c in obs["leiden_res_1.0"]["color"][:]] == [0xFF0000FF, 0x00FF00FF, 0x0000FFFF]
    assert root["var"]["feature_type"]["codes"].shape == (N_VAR,)
    assert root["var"].attrs["_index"] == "feature_id"


def test_readable_with_plain_anndata(tmp_path: Path) -> None:
    table = _make_table()
    path = write_atera_cell_feature_matrix(table, tmp_path)
    root = _open(path)
    obs = ad.io.read_elem(root["obs"])
    assert obs.index.tolist() == table.obs.index.tolist()
    x = sparse_dataset(root["X"])[:]
    assert np.array_equal(x.toarray(), table.X.toarray())


@pytest.mark.parametrize("make", [None, _lazy, lambda counts: counts], ids=["csr", "dask", "dense"])
def test_feature_major_is_csc(tmp_path: Path, make: Any) -> None:
    table = _make_table(make)
    path = write_atera_cell_feature_matrix(table, tmp_path, major_axis="feature", chunk_size=7, row_chunk_size=4)
    root = _open(path)
    assert dict(root.attrs)["matrix_properties"]["major_axis"] == "feature"
    assert root["X"].attrs["encoding-type"] == "csc_matrix"
    assert root["X"]["indptr"].shape == (N_VAR + 1,)
    assert np.array_equal(sparse_dataset(root["X"])[:].toarray(), _make_table().X.toarray())


def test_x_overflowing_int32_is_rejected(tmp_path: Path) -> None:
    table = _make_table()
    table.X = table.X.astype(np.float32) * 3e9
    with pytest.raises(ValueError, match="integer counts"):
        write_atera_cell_feature_matrix(table, tmp_path)
    assert not list(tmp_path.glob("*.zip"))
    assert not list(tmp_path.iterdir())  # no scratch files left behind


def test_missing_cell_id_is_rejected(tmp_path: Path) -> None:
    table = _make_table()
    del table.obs["cell_id"]
    with pytest.raises(ValueError, match="cell_id"):
        write_atera_cell_feature_matrix(table, tmp_path)


def test_x_layer_writes_raw_counts_when_x_is_normalised(tmp_path: Path) -> None:
    table = _make_table()
    counts = table.X.copy()
    table.layers["counts"] = counts
    table.X = table.X.astype(np.float32).multiply(0.37).tocsr()  # e.g. normalize_total + log1p in place
    with pytest.raises(ValueError, match="x_layer"):
        write_atera_cell_feature_matrix(table, tmp_path)
    with pytest.raises(KeyError, match="nope"):
        write_atera_cell_feature_matrix(table, tmp_path, x_layer="nope")

    write_atera_cell_feature_matrix(table, tmp_path, x_layer="counts")
    back, _ = _get_table(tmp_path, var_columns="all")
    assert np.array_equal(back.X.compute().toarray(), counts.toarray())


def test_colors_survive_a_roundtrip(tmp_path: Path) -> None:
    write_atera_cell_feature_matrix(_make_table(), tmp_path)
    back, _ = _get_table(tmp_path, var_columns="all")
    assert back.uns["leiden_res_1.0_colors"] == ["#ff0000ff", "#00ff00ff", "#0000ffff"]
    assert "many_colors" not in back.uns


def test_non_integer_x_is_rejected(tmp_path: Path) -> None:
    table = _make_table()
    table.X = table.X.astype(np.float32) * 0.5
    with pytest.raises(ValueError, match="integer counts"):
        write_atera_cell_feature_matrix(table, tmp_path)


def test_existing_file_requires_overwrite(tmp_path: Path) -> None:
    table = _make_table()
    path = write_atera_cell_feature_matrix(table, tmp_path)
    before = path.read_bytes()
    with pytest.raises(FileExistsError, match="overwrite=True"):
        write_atera_cell_feature_matrix(table, tmp_path)
    assert path.read_bytes() == before  # untouched, and no scratch file left behind
    assert [p.name for p in tmp_path.iterdir()] == [path.name]
    assert write_atera_cell_feature_matrix(table, tmp_path, overwrite=True) == path


def test_existing_directory_is_rejected_even_with_overwrite(tmp_path: Path) -> None:
    target = tmp_path / "matrix.zarr.zip"
    target.mkdir()
    with pytest.raises(IsADirectoryError, match="is a directory"):
        write_atera_cell_feature_matrix(_make_table(), target, overwrite=True)
    assert target.is_dir()


@pytest.mark.parametrize("color", ["red", "#ff00", "#gg0000", "#ff0000ff00", ""])
def test_invalid_color_is_rejected(tmp_path: Path, color: str) -> None:
    table = _make_table()
    table.uns["leiden_res_1.0_colors"] = [color, "#00ff00", "#0000ff"]
    with pytest.raises(ValueError, match="Invalid color"):
        write_atera_cell_feature_matrix(table, tmp_path)


def test_obs_index_edited_after_the_barcode_column_warns(tmp_path: Path) -> None:
    table = _make_table()
    table.obs.insert(0, "barcode", table.obs.index.astype(str))
    table.obs_names = [f"renamed-{i}" for i in range(N_OBS)]
    with pytest.warns(UserWarning, match="barcode.*differs from its obs_names"):
        path = write_atera_cell_feature_matrix(table, tmp_path)
    back, _ = _get_table(path.parent, var_columns="all")
    assert list(back.obs["barcode"].astype(str))[:2] == ["cell-0", "cell-1"]  # the column wins, as documented


def test_var_index_edited_after_the_feature_id_column_warns(tmp_path: Path) -> None:
    table = _make_table()
    table.var.insert(0, "feature_id", table.var.index.astype(str))
    table.var_names = [f"renamed-{i}" for i in range(N_VAR)]
    with pytest.warns(UserWarning, match="feature_id.*differs from its var_names"):
        write_atera_cell_feature_matrix(table, tmp_path)


def test_matching_index_column_does_not_warn(tmp_path: Path, recwarn: pytest.WarningsRecorder) -> None:
    table = _make_table()
    table.obs.insert(0, "barcode", table.obs.index.astype(str))
    write_atera_cell_feature_matrix(table, tmp_path)
    assert not [w for w in recwarn if "differs from its" in str(w.message)]


def test_duplicate_index_column_is_rejected(tmp_path: Path) -> None:
    table = _make_table()
    table.obs.insert(0, "barcode", ["same"] * N_OBS)
    with pytest.warns(UserWarning), pytest.raises(ValueError, match="must be unique"):
        write_atera_cell_feature_matrix(table, tmp_path)


@pytest.mark.parametrize("major_axis", ["cell", "feature"])
def test_scipy_csc_input_is_not_modified(tmp_path: Path, major_axis: str) -> None:
    def unsorted_csc(counts: np.ndarray) -> csc_matrix:
        x = csr_matrix(counts).tocsc()
        for start, stop in pairwise(x.indptr):  # reverse the row indices of each column
            x.indices[start:stop] = x.indices[start:stop][::-1].copy()
            x.data[start:stop] = x.data[start:stop][::-1].copy()
        x.has_sorted_indices = False
        return x

    table = _make_table(unsorted_csc)
    expected = table.X.toarray()
    # compare the arrays too: sorting the indices in place would not change `toarray()`
    indices, data = table.X.indices.copy(), table.X.data.copy()
    path = write_atera_cell_feature_matrix(table, tmp_path, major_axis=major_axis, chunk_size=7)
    assert np.array_equal(sparse_dataset(_open(path)["X"])[:].toarray(), expected)
    assert np.array_equal(table.X.indices, indices)
    assert np.array_equal(table.X.data, data)


def test_dask_blocks_are_capped_at_row_chunk_size() -> None:
    counts = np.ones((N_OBS, N_VAR), dtype=np.float32)
    # chunked by columns only: one block holding everything, unless the rows are rechunked too
    by_columns = da.from_array(csr_matrix(counts), chunks=(N_OBS, 2), asarray=False)
    assert [b.shape[0] for b in _csr_blocks(by_columns, N_OBS, 10, None)] == [10, 10, 5]
    # chunks already small enough are left alone (not merged up to `row_chunk_size`)
    small = da.from_array(csr_matrix(counts), chunks=(4, N_VAR), asarray=False)
    assert [b.shape[0] for b in _csr_blocks(small, N_OBS, 10, None)] == [4, 4, 4, 4, 4, 4, 1]


@pytest.mark.parametrize(
    "chunks",
    [
        ((26,), (2, 3)),  # blocks: 3 x 8, 2
        ((2, 2, 7, 15), (5,)),  # blocks: 2 | 2 | 3, 3, 1 | 3 x 5
        ((3,) * 8 + (2,), (5,)),  # blocks: unchanged
    ],
)
def test_csr_blocks_compute_each_source_chunk_once(chunks: tuple[tuple[int, ...], ...]) -> None:
    x = np.arange(26 * 5, dtype=np.float32).reshape(26, 5)
    computed = []  # source chunks, in order of computation

    def record(block: np.ndarray, block_info: dict[Any, Any]) -> np.ndarray:
        computed.append(block_info[0]["chunk-location"])
        return block

    lazy = da.from_array(x, chunks=chunks).map_blocks(record, dtype=x.dtype, meta=np.empty((0, 0), x.dtype))
    blocks = list(_csr_blocks(lazy, n_obs=26, row_chunk_size=3, n_threads=2))

    # no source chunk is computed twice
    assert sorted(computed) == sorted(np.ndindex(lazy.numblocks))
    # blocks are CSR and capped at `row_chunk_size`
    assert all(isspmatrix_csr(block) and block.shape[0] <= 3 for block in blocks)
    # values and row order are preserved
    np.testing.assert_array_equal(vstack(blocks).toarray(), x)
