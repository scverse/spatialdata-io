import json
import math
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np
import pandas as pd
import pytest
import tifffile
import zarr
from click.testing import CliRunner
from pytest_mock import MockerFixture
from spatialdata import match_table_to_element, read_zarr
from spatialdata.models import get_table_keys
from spatialdata.transformations import get_transformation

from spatialdata_io.__main__ import xenium_wrapper
from spatialdata_io.readers.xenium import (
    _cell_id_str_from_prefix_suffix_uint32_reference,
    _warn_if_scaled_protein,
    cell_id_str_from_prefix_suffix_uint32,
    prefix_suffix_uint32_from_cell_id_str,
    xenium,
)
from tests._utils import skip_if_below_python_version


def test_cell_id_str_from_prefix_suffix_uint32() -> None:
    cell_id_prefix = np.array([1, 1437536272, 1437536273], dtype=np.uint32)
    dataset_suffix = np.array([1, 1, 2])
    expected = np.array(["aaaaaaab-1", "ffkpbaba-1", "ffkpbabb-2"])

    result = cell_id_str_from_prefix_suffix_uint32(cell_id_prefix, dataset_suffix)
    reference = _cell_id_str_from_prefix_suffix_uint32_reference(cell_id_prefix, dataset_suffix)
    assert np.array_equal(result, expected)
    assert np.array_equal(reference, expected)


def test_cell_id_str_optimized_matches_reference() -> None:
    rng = np.random.default_rng(42)
    cell_id_prefix = rng.integers(0, 2**32, size=10_000, dtype=np.uint32)
    dataset_suffix = rng.integers(0, 10, size=10_000)

    result = cell_id_str_from_prefix_suffix_uint32(cell_id_prefix, dataset_suffix)
    reference = _cell_id_str_from_prefix_suffix_uint32_reference(cell_id_prefix, dataset_suffix)
    assert np.array_equal(result, reference)


def test_prefix_suffix_uint32_from_cell_id_str() -> None:
    cell_id_str = np.array(["aaaaaaab-1", "ffkpbaba-1", "ffkpbabb-2"])

    cell_id_prefix, dataset_suffix = prefix_suffix_uint32_from_cell_id_str(cell_id_str)
    assert np.array_equal(cell_id_prefix, np.array([1, 1437536272, 1437536273], dtype=np.uint32))
    assert np.array_equal(dataset_suffix, np.array([1, 1, 2]))


def test_roundtrip_with_data_limits() -> None:
    # min and max values for uint32
    cell_id_prefix = np.array([0, 4294967295], dtype=np.uint32)
    dataset_suffix = np.array([1, 1])
    cell_id_str = np.array(["aaaaaaaa-1", "pppppppp-1"])
    f0 = cell_id_str_from_prefix_suffix_uint32
    f1 = prefix_suffix_uint32_from_cell_id_str
    assert np.array_equal(cell_id_prefix, f1(f0(cell_id_prefix, dataset_suffix))[0])
    assert np.array_equal(dataset_suffix, f1(f0(cell_id_prefix, dataset_suffix))[1])
    assert np.array_equal(cell_id_str, f0(*f1(cell_id_str)))


def _write_xenium_v3_focus(directory: Path) -> None:
    directory.mkdir(parents=True)
    files = [directory / f"morphology_focus_{i:04}.ome.tif" for i in range(4)]
    ids = [f"urn:uuid:00000000-0000-0000-0000-{i + 1:012}" for i in range(4)]
    channels = "".join(f'<Channel ID="Channel:0:{i}" SamplesPerPixel="1"/>' for i in range(4))
    # Each file stores one plane. The OME metadata links all four channel files.
    planes = "".join(
        f'<TiffData IFD="0" FirstC="{i}" FirstT="0" FirstZ="0" PlaneCount="1">'
        f'<UUID FileName="{file.name}">{ids[i]}</UUID></TiffData>'
        for i, file in enumerate(files)
    )
    for i, file in enumerate(files):
        metadata = (
            f'<OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06" UUID="{ids[i]}">'
            '<Image ID="Image:0"><Pixels ID="Pixels:0" DimensionOrder="XYCZT" Type="uint16" '
            f'SizeX="16" SizeY="16" SizeC="4" SizeZ="1" SizeT="1">{channels}{planes}</Pixels></Image></OME>'
        )
        tifffile.imwrite(file, np.full((16, 16), 17 + i, dtype=np.uint16), description=metadata, metadata=None)


@pytest.fixture
def xenium_v3_synthetic(tmp_path: Path) -> Path:
    path = tmp_path / "xenium-v3"
    _write_xenium_v3_focus(path / "morphology_focus")
    (path / "experiment.xenium").write_text(
        json.dumps({"analysis_sw_version": "xenium-3.0.0", "pixel_size": 0.5, "z_step_size": 2.5}), encoding="utf-8"
    )
    tifffile.imwrite(
        path / "morphology.ome.tif",
        np.arange(3 * 16 * 16, dtype=np.uint16).reshape(3, 16, 16),
        photometric="minisblack",
        metadata={"axes": "ZYX"},
    )

    cells = np.zeros((16, 16), dtype=np.uint16)
    cells[1:8, 1:8] = 1
    cells[8:15, 8:15] = 2
    nuclei = np.zeros_like(cells)
    nuclei[2:4, 2:4] = 1
    nuclei[5:7, 5:7] = 2
    with zarr.storage.ZipStore(path / "cells.zarr.zip", mode="w") as store:
        group = zarr.group(store=store, zarr_format=2)
        group.create_array("cell_id", data=np.array([[1, 1], [3, 1]], dtype=np.uint32))
        group.create_array("masks/0", data=nuclei)
        group.create_array("masks/1", data=cells)
        group.create_array("polygon_sets/0/cell_index", data=np.array([0, 0], dtype=np.int64))
        group.create_array("polygon_sets/1/cell_index", data=np.array([0, 1], dtype=np.int64))
        summary = np.zeros((2, 8))
        summary[:, -2:] = [[2, 2], [4, 0]]
        group.create_array(
            "cell_summary",
            data=summary,
            attributes={
                "column_names": [
                    "cell_centroid_x",
                    "cell_centroid_y",
                    "cell_area",
                    "nucleus_centroid_x",
                    "nucleus_centroid_y",
                    "nucleus_area",
                    "z_level",
                    "nucleus_count",
                ]
            },
        )

    ids = ["aaaaaaab-1", "aaaaaaad-1"]
    pd.DataFrame(
        {"cell_id": ids, "x_centroid": [2.0, 5.0], "y_centroid": [2.0, 5.0], "cell_area": [4.0, 4.0]}
    ).to_parquet(path / "cells.parquet")
    for element, polygons in {"cell": [(1, 1, 8), (2, 8, 15)], "nucleus": [(1, 2, 4), (2, 5, 7)]}.items():
        vertices = [
            (label, x * 0.5, y * 0.5)
            for label, lo, hi in polygons
            for x, y in [(lo, lo), (hi, lo), (hi, hi), (lo, hi), (lo, lo)]
        ]
        pd.DataFrame(vertices, columns=["label_id", "vertex_x", "vertex_y"]).to_parquet(
            path / f"{element}_boundaries.parquet"
        )
    pd.DataFrame(
        {
            "cell_id": ids,
            "feature_name": ["fixture-feature", "fixture-control"],
            "x_location": [2.0, 5.0],
            "y_location": [2.0, 5.0],
            "z_location": [2.0, 4.0],
        }
    ).to_parquet(path / "transcripts.parquet")
    with h5py.File(path / "cell_feature_matrix.h5", "w") as h5:
        matrix = h5.create_group("matrix")
        matrix["barcodes"] = np.array(ids, dtype="S")
        matrix["shape"] = [2, 2]
        matrix["data"] = [2, 1, 5, 3]
        matrix["indices"] = [0, 1, 0, 1]
        matrix["indptr"] = [0, 2, 4]
        features = matrix.create_group("features")
        features["id"] = [b"fixture-id", b"fixture-control-id"]
        features["name"] = [b"fixture-feature", b"fixture-control"]
        features["feature_type"] = [b"Gene Expression", b"Genomic Control"]
        features["genome"] = [b"fixture", b"fixture"]
    return path


@pytest.mark.parametrize("use_cli", [False, True], ids=["reader", "cli"])
def test_synthetic_xenium_v3(xenium_v3_synthetic: Path, tmp_path: Path, runner: CliRunner, use_cli: bool) -> None:
    if use_cli:
        output = tmp_path / "data.zarr"
        result = runner.invoke(
            xenium_wrapper,
            [
                "--input",
                str(xenium_v3_synthetic),
                "--output",
                str(output),
                "--morphology-z-stack",
                "True",
                "--gex-only",
                "False",
                "--image-models-kwargs",
                '{"scale_factors": null}',
                "--labels-models-kwargs",
                '{"scale_factors": null}',
            ],
        )
        assert result.exit_code == 0, (result.output, result.exception)
        sdata = read_zarr(output)
    else:
        sdata = xenium(
            xenium_v3_synthetic,
            morphology_z_stack=True,
            gex_only=False,
            image_models_kwargs={"scale_factors": None},
            labels_models_kwargs={"scale_factors": None},
        )

    focus = sdata.images["morphology_focus"]
    assert focus.dims == ("c", "y", "x")
    assert focus.coords["c"].values.tolist() == ["DAPI", "ATP1A1/CD45/E-Cadherin", "18S", "AlphaSMA/Vimentin"]
    np.testing.assert_array_equal(focus.values, np.broadcast_to(np.arange(17, 21)[:, None, None], (4, 16, 16)))
    stack = sdata.images["morphology_z_stack"]
    assert stack.dims == ("c", "z", "y", "x")
    assert stack.coords["c"].values.tolist() == ["DAPI"]
    np.testing.assert_array_equal(stack.values, np.arange(3 * 16 * 16).reshape(1, 3, 16, 16))
    np.testing.assert_array_equal(
        get_transformation(stack).to_affine_matrix(("z", "y", "x"), ("z", "y", "x")), np.diag([2.5, 1, 1, 1])
    )
    assert set(np.unique(sdata.labels["cell_labels"].values)) == {0, 1, 2}
    assert set(np.unique(sdata.labels["nucleus_labels"].values)) == {0, 1, 2}
    table = sdata.tables["table"]
    assert get_table_keys(table)[2] == "cell_labels"
    assert table.obs["cell_id"].tolist() == ["aaaaaaab-1", "aaaaaaad-1"]
    assert table.obs["cell_labels"].tolist() == [1, 2]
    assert table.obs["nucleus_count"].tolist() == [2, 0]
    assert table.obs["z_level"].tolist() == [2, 4]
    np.testing.assert_array_equal(table.X.toarray(), [[2, 1], [5, 3]])
    assert set(table.var["feature_types"]) == {"Gene Expression", "Genomic Control"}
    assert set(sdata.shapes["cell_boundaries"].index) == set(table.obs["cell_id"])
    assert sdata.shapes["nucleus_boundaries"].index.tolist() == [1, 2]
    assert sdata.shapes["nucleus_boundaries"]["cell_id"].tolist() == ["aaaaaaab-1", "aaaaaaab-1"]
    assert len(sdata.points["transcripts"]) == 2
    assert match_table_to_element(sdata, element_name="cell_labels", table_name="table").n_obs == 2


# See https://github.com/scverse/spatialdata-io/blob/main/.github/workflows/prepare_test_data.yaml for instructions on
# how to download and place the data on disk
XENIUM_XOA3_MOUSE = "Xenium_Prime_Mouse_Ileum_tiny_outs"


@skip_if_below_python_version()
@pytest.mark.parametrize(
    "dataset,expected",
    [
        (
            "Xenium_V1_human_Breast_2fov_outs",
            "{'y': (0, 3529), 'x': (0, 5792), 'z': (10, 25)}",
        ),
        (
            "Xenium_V1_human_Lung_2fov_outs",
            "{'y': (0, 3553), 'x': (0, 5793), 'z': (7, 32)}",
        ),
        (
            "Xenium_V1_Protein_Human_Kidney_tiny_outs",
            "{'y': (0, 6915), 'x': (0, 2963), 'z': (6, 22)}",
        ),
        (XENIUM_XOA3_MOUSE, "{'y': (0, 3522), 'x': (0, 5789), 'z': (7, 32)}"),
    ],
)
def test_example_data_data_extent(dataset: str, expected: str) -> None:
    f = Path("./data") / dataset
    assert f.is_dir()
    sdata = xenium(f, cells_as_circles=False)
    from spatialdata import get_extent

    extent = get_extent(sdata, exact=False)
    extent = {ax: (math.floor(extent[ax][0]), math.ceil(extent[ax][1])) for ax in extent}
    assert str(extent) == expected


@skip_if_below_python_version()
@pytest.mark.parametrize(
    "dataset",
    [
        "Xenium_V1_human_Breast_2fov_outs",
        "Xenium_V1_human_Lung_2fov_outs",
        "Xenium_V1_Protein_Human_Kidney_tiny_outs",
        XENIUM_XOA3_MOUSE,
    ],
)
def test_example_data_index_integrity(dataset: str) -> None:
    f = Path("./data") / dataset
    assert f.is_dir()
    sdata = xenium(f, cells_as_circles=False)

    if dataset == XENIUM_XOA3_MOUSE:
        table = sdata["table"]
        assert table.n_obs == 23
        assert "morphology_z_stack" not in sdata.images
        assert get_table_keys(table) == ("cell_labels", "region", "cell_labels")
        assert set(table.obs["cell_id"]) == set(sdata["cell_boundaries"].index)
        assert set(table.obs["cell_labels"]) == _label_ids(sdata["cell_labels"])
        assert set(sdata["nucleus_boundaries"].index) == _label_ids(sdata["nucleus_labels"])
        assert set(sdata["nucleus_boundaries"]["cell_id"]) == set(table.obs["cell_id"])
        assert match_table_to_element(sdata, element_name="cell_labels", table_name="table").n_obs == 23
        assert len(sdata["transcripts"]) == 1985
    elif dataset == "Xenium_V1_human_Breast_2fov_outs":
        # fmt: off
        # test elements
        assert sdata["morphology_focus"]["scale0"]["image"].sel(c="DAPI", y=20.5, x=20.5).data.compute() == 94
        assert sdata["morphology_focus"]["scale0"]["image"].sel(c="AlphaSMA/Vimentin", y=3528.5, x=5775.5).data.compute() == 1
        assert sdata["cell_labels"]["scale0"]["image"].sel(y=73.5, x=33.5).data.compute() == 4088
        assert sdata["cell_labels"]["scale0"]["image"].sel(y=76.5, x=33.5).data.compute() == 4081
        assert sdata["nucleus_labels"]["scale0"]["image"].sel(y=11.5, x=1687.5).data.compute() == 5030
        assert sdata["nucleus_labels"]["scale0"]["image"].sel(y=3515.5, x=4618.5).data.compute() == 6392
        assert np.allclose(sdata['transcripts'].compute().loc[[0, 10000, 1113949]]['x'], [2.608911, 194.917831, 1227.499268])
        assert np.isclose(sdata['cell_boundaries'].loc['oipggjko-1'].geometry.centroid.x,736.4864931162789)
        assert sdata['cell_boundaries'].index.name == 'cell_id'
        index = sdata['nucleus_boundaries']['cell_id'].index[sdata['nucleus_boundaries']['cell_id'].eq('oipggjko-1')][0]
        assert np.isclose(sdata['nucleus_boundaries'].loc[index].geometry.centroid.x,736.4931256878282)
        assert np.array_equal(sdata['table'].X.indices[:3], [1, 3, 34])
        # fmt: on

        # test table annotation
        region, region_key, instance_key = get_table_keys(sdata["table"])
        assert region == "cell_labels"
        matched_table = match_table_to_element(sdata, element_name=region, table_name="table")
        assert len(matched_table) == 7275
        assert matched_table.obs["cell_id"][:3].tolist() == [
            "aaaiikim-1",
            "aaaljapa-1",
            "aabhbgmg-1",
        ]
    elif dataset == "Xenium_V1_human_Lung_2fov_outs":
        # fmt: off
        # test elements
        assert sdata["morphology_focus"]["scale0"]["image"].sel(c="DAPI", y=0.5, x=2215.5).data.compute() == 1
        assert sdata["morphology_focus"]["scale0"]["image"].sel(c="DAPI", y=11.5, x=4437.5).data.compute() == 2007
        assert sdata["cell_labels"]["scale0"]["image"].sel(y=0.5, x=2940.5).data.compute() == 2605
        assert sdata["cell_labels"]["scale0"]["image"].sel(y=3.5, x=4801.5).data.compute() == 7618
        assert sdata["nucleus_labels"]["scale0"]["image"].sel(y=8.5, x=4359.5).data.compute() == 7000
        assert sdata["nucleus_labels"]["scale0"]["image"].sel(y=18.5, x=3015.5).data.compute() == 2764
        assert np.allclose(sdata['transcripts'].compute().loc[[0, 10000, 20000]]['x'], [174.258392, 12.210024, 214.759186])
        assert np.isclose(sdata['cell_boundaries'].loc['aaanbaof-1'].geometry.centroid.x, 43.96894317275074)
        assert sdata['cell_boundaries'].index.name == 'cell_id'
        index = sdata['nucleus_boundaries']['cell_id'].index[sdata['nucleus_boundaries']['cell_id'].eq('aaanbaof-1')][0]
        assert np.isclose(sdata['nucleus_boundaries'].loc[index].geometry.centroid.x,43.31874577809517)
        assert np.array_equal(sdata['table'].X.indices[:3], [1, 8, 19])
        # fmt: on

        # test table annotation
        region, region_key, instance_key = get_table_keys(sdata["table"])
        assert region == "cell_labels"
        matched_table = match_table_to_element(sdata, element_name=region, table_name="table")
        assert len(matched_table) == 11898
        assert matched_table.obs["cell_id"][:3].tolist() == [
            "aaafiiei-1",
            "aaanbaof-1",
            "aabdiein-1",
        ]
    else:
        assert dataset == "Xenium_V1_Protein_Human_Kidney_tiny_outs"
        # fmt: off
        # test elements
        assert sdata["morphology_focus"]["scale0"]["image"].sel(c="VISTA", y=2876.5, x=32.5).data.compute() == 99
        assert sdata["morphology_focus"]["scale0"]["image"].sel(c="VISTA", y=4040.5, x=28.5).data.compute() == 103
        assert sdata["cell_labels"]["scale0"]["image"].sel(y=128.5, x=297.5).data.compute() == 358
        assert sdata["cell_labels"]["scale0"]["image"].sel(y=4059.5, x=637.5).data.compute() == 340
        assert sdata["nucleus_labels"]["scale0"]["image"].sel(y=151.5, x=297.5).data.compute() == 368
        assert sdata["nucleus_labels"]["scale0"]["image"].sel(y=4039.5, x=93.5).data.compute() == 274
        assert np.allclose(sdata['transcripts'].compute().loc[[0, 10000, 20000]]['x'], [43.296875, 62.484375, 93.125])
        assert np.isclose(sdata['cell_boundaries'].loc['aadmbfof-1'].geometry.centroid.x, 64.54541104696033)
        assert sdata['cell_boundaries'].index.name == 'cell_id'
        index = sdata['nucleus_boundaries']['cell_id'].index[sdata['nucleus_boundaries']['cell_id'].eq('aadmbfof-1')][0]
        assert np.isclose(sdata['nucleus_boundaries'].loc[index].geometry.centroid.x, 65.43305896114295)
        assert np.array_equal(sdata['table'].X.indices[:3], [3, 49, 53])
        # fmt: on

        # test table annotation
        region, region_key, instance_key = get_table_keys(sdata["table"])
        assert region == "cell_labels"
        matched_table = match_table_to_element(sdata, element_name=region, table_name="table")
        assert len(matched_table) == 358
        assert matched_table.obs["cell_id"][:3].tolist() == [
            "aadmbfof-1",
            "aageapbo-1",
            "aakefffb-1",
        ]


@skip_if_below_python_version()
@pytest.mark.parametrize(
    "dataset",
    [
        "Xenium_V1_human_Breast_2fov_outs",
        "Xenium_V1_human_Lung_2fov_outs",
        "Xenium_V1_Protein_Human_Kidney_tiny_outs",
        XENIUM_XOA3_MOUSE,
    ],
)
def test_cli_xenium(runner: CliRunner, dataset: str) -> None:
    f = Path("./data") / dataset
    assert f.is_dir()
    with TemporaryDirectory() as tmpdir:
        output_zarr = Path(tmpdir) / "data.zarr"
        result = runner.invoke(
            xenium_wrapper,
            [
                "--input",
                str(f),
                "--output",
                str(output_zarr),
            ],
        )
        assert result.exit_code == 0, result.output
        sdata = read_zarr(output_zarr)
        if dataset == XENIUM_XOA3_MOUSE:
            assert match_table_to_element(sdata, element_name="cell_labels", table_name="table").n_obs == 23


@skip_if_below_python_version()
@pytest.mark.parametrize("dataset", [XENIUM_XOA3_MOUSE])
def test_xenium_morphology_z_stack(dataset: str) -> None:
    sdata = xenium(
        Path("./data") / dataset,
        cells_boundaries=False,
        nucleus_boundaries=False,
        cells_labels=False,
        nucleus_labels=False,
        cells_table=False,
        transcripts=False,
        morphology_focus=False,
        morphology_z_stack=True,
    )
    stack = sdata.images["morphology_z_stack"]
    assert stack.dims == ("c", "z", "y", "x")
    assert stack.shape == (1, 11, 3522, 5789)
    np.testing.assert_array_equal(
        stack.isel(c=0, y=1761, x=2894).values,
        [5650, 5201, 5029, 4304, 3211, 3524, 4062, 4929, 5725, 5756, 5320],
    )


# A real pre-1.3.0 (XOA 1.0.2) bundle reduced to the CSV outputs a GEO deposit typically keeps:
# cells.csv.gz, cell/nucleus_boundaries.csv.gz, transcripts.csv.gz, cell_feature_matrix.h5,
# experiment.xenium -- no parquet and no cells.zarr.zip. Subset to 30 cells of the 10x Mouse Brain
# dataset (sddb 104cz).
XENIUM_CSV_ONLY = Path(__file__).parent / "fixtures" / "xenium-1.0.2-csv-tiny"


def test_xenium_csv_only_bundle() -> None:
    # defaults: cells_as_circles=False, cells_labels/nucleus_labels=True. The labels, which live only
    # in cells.zarr.zip, are reconstructed by rasterizing the boundary polygons read from the CSVs.
    sdata = xenium(
        XENIUM_CSV_ONLY,
        morphology_mip=False,
        morphology_focus=False,
        aligned_images=False,
    )
    assert sdata["table"].n_obs == 30
    assert len(sdata["cell_boundaries"]) == 30
    assert len(sdata["nucleus_boundaries"]) == 30
    assert len(sdata["transcripts"]) > 0
    # labels reconstructed from the boundaries, keyed by the 30 integer cell_ids
    for name in ("cell_labels", "nucleus_labels"):
        assert _label_ids(sdata[name]) == set(range(1, 31))


def test_xenium_csv_only_circles() -> None:
    sdata = xenium(
        XENIUM_CSV_ONLY,
        cells_as_circles=True,
        morphology_mip=False,
        morphology_focus=False,
        aligned_images=False,
    )
    assert len(sdata["cell_circles"]) == 30


def test_xenium_csv_only_uncompressed(tmp_path: Path) -> None:
    # some GEO deposits ship uncompressed .csv rather than .csv.gz
    import gzip
    import shutil

    for f in XENIUM_CSV_ONLY.iterdir():
        if f.suffixes[-2:] == [".csv", ".gz"]:
            with gzip.open(f, "rb") as src, open(tmp_path / f.stem, "wb") as dst:  # f.stem drops .gz
                shutil.copyfileobj(src, dst)
        else:
            shutil.copy(f, tmp_path / f.name)

    sdata = xenium(tmp_path, morphology_mip=False, morphology_focus=False, aligned_images=False)
    assert sdata["table"].n_obs == 30
    assert len(sdata["cell_boundaries"]) == 30


def test_xenium_csv_only_mtx_matrix(tmp_path: Path) -> None:
    # some GEO deposits ship the MatrixMarket cell_feature_matrix/ dir instead of the .h5
    import gzip
    import shutil

    import scanpy as sc
    from scipy.io import mmwrite

    for f in XENIUM_CSV_ONLY.iterdir():
        if f.name != "cell_feature_matrix.h5":
            shutil.copy(f, tmp_path / f.name)
    adata = sc.read_10x_h5(XENIUM_CSV_ONLY / "cell_feature_matrix.h5", gex_only=False)
    mdir = tmp_path / "cell_feature_matrix"
    mdir.mkdir()
    with gzip.open(mdir / "matrix.mtx.gz", "wb") as fh:
        mmwrite(fh, adata.X.T)  # type: ignore[arg-type]  # MatrixMarket is features x barcodes
    with gzip.open(mdir / "features.tsv.gz", "wt") as fh:
        for gid, name, ft in zip(adata.var["gene_ids"], adata.var_names, adata.var["feature_types"], strict=True):
            fh.write(f"{gid}\t{name}\t{ft}\n")
    with gzip.open(mdir / "barcodes.tsv.gz", "wt") as fh:
        fh.writelines(f"{b}\n" for b in adata.obs_names)

    sdata = xenium(tmp_path, morphology_mip=False, morphology_focus=False, aligned_images=False)
    assert sdata["table"].n_obs == 30
    assert "cell_labels" in sdata.labels


def test_warn_if_scaled_protein() -> None:
    # protein counts read outside HDF5 cannot be descaled (the factor lives only in the .h5), so warn
    from anndata import AnnData

    gex = AnnData(np.zeros((2, 1)), var=pd.DataFrame({"feature_types": ["Gene Expression"]}))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _warn_if_scaled_protein(gex)  # no protein -> no warning

    prot = AnnData(np.zeros((2, 1)), var=pd.DataFrame({"feature_types": ["Protein Expression"]}))
    with pytest.warns(UserWarning, match="scaled units"):
        _warn_if_scaled_protein(prot)


# A v2/v3 (XOA 3.0.0) CSV-only bundle: hex cell_ids, and a label_id column in the boundary CSVs.
# Subset to 12 cells of the 10x Xenium Prime Mouse Brain dataset (sddb efli2b4vhc).
XENIUM_CSV_HEX = Path(__file__).parent / "fixtures" / "xenium-3.0.0-csv-hex-tiny"


def _label_ids(element: object) -> set[int]:
    import xarray as xr
    from xarray import DataTree

    if isinstance(element, DataTree):  # multiscale: take full-res scale0
        node = element["scale0"]
        element = node[str(next(iter(node.data_vars)))]
    assert isinstance(element, xr.DataArray)
    return set(np.unique(np.asarray(element.data)).tolist()) - {0}


def test_xenium_csv_only_hex_labels() -> None:
    # for hex cell_ids the integer raster label comes from the boundary CSVs' label_id column, and
    # multinucleate cells yield more nucleus labels than cells
    sdata = xenium(
        XENIUM_CSV_HEX, morphology_mip=False, morphology_focus=False, aligned_images=False, transcripts=False
    )
    assert sdata["table"].n_obs == 12
    assert isinstance(sdata["table"].obs["cell_id"].iloc[0], str)  # hex ids
    # the raster labels must be the true (non-contiguous) label_id, and must match the table column
    # the instance key resolves against -- not a 1..N rank (which would silently mis-join)
    cell_label_ids = _label_ids(sdata["cell_labels"])
    assert cell_label_ids == set(sdata["table"].obs["cell_labels"])
    assert max(cell_label_ids) > 12  # genuine label_ids have gaps; a 1..12 rank would fail this
    assert len(_label_ids(sdata["nucleus_labels"])) >= 12  # >= cells (multinucleate)


@skip_if_below_python_version()
@pytest.mark.parametrize(
    (
        "dataset",
        "gex_only",
    ),
    [
        ("Xenium_V1_human_Lung_2fov_outs", False),
        ("Xenium_V1_human_Lung_2fov_outs", True),
        ("Xenium_V1_Human_Ovary_tiny_outs", False),
        ("Xenium_V1_Human_Ovary_tiny_outs", True),
        ("Xenium_V1_MultiCellSeg_Human_Ovary_tiny_outs", False),
        ("Xenium_V1_MultiCellSeg_Human_Ovary_tiny_outs", True),
        ("Xenium_V1_Protein_Human_Kidney_tiny_outs", False),
        ("Xenium_V1_Protein_Human_Kidney_tiny_outs", True),
        (XENIUM_XOA3_MOUSE, False),
        (XENIUM_XOA3_MOUSE, True),
    ],
)
def test_xenium_other_feature_types(dataset: str, gex_only: bool) -> None:
    f = Path("./data") / dataset
    assert f.is_dir()
    sdata = xenium(f, cells_as_circles=False, gex_only=gex_only)
    if gex_only:
        assert set(sdata["table"].var["feature_types"]) == {"Gene Expression"}
    elif dataset == XENIUM_XOA3_MOUSE:
        assert set(sdata["table"].var["feature_types"]) == {
            "Deprecated Codeword",
            "Gene Expression",
            "Genomic Control",
            "Negative Control Codeword",
            "Negative Control Probe",
            "Unassigned Codeword",
        }
    elif dataset == "Xenium_V1_human_Lung_2fov_outs":
        assert set(sdata["table"].var["feature_types"]) == {
            "Deprecated Codeword",
            "Gene Expression",
            "Negative Control Codeword",
            "Negative Control Probe",
            "Unassigned Codeword",
        }
    elif dataset in {"Xenium_V1_Human_Ovary_tiny_outs", "Xenium_V1_MultiCellSeg_Human_Ovary_tiny_outs"}:
        assert set(sdata["table"].var["feature_types"]) == {
            "Gene Expression",
            "Genomic Control",
            "Negative Control Codeword",
            "Negative Control Probe",
            "Unassigned Codeword",
        }
    elif dataset == "Xenium_V1_Protein_Human_Kidney_tiny_outs":
        assert set(sdata["table"].var["feature_types"]) == {
            "Gene Expression",
            "Genomic Control",
            "Negative Control Codeword",
            "Negative Control Probe",
            "Protein Expression",
            "Unassigned Codeword",
        }
        # Protein feature
        assert np.allclose(
            sdata["table"].X[0:3, sdata["table"].var_names.str.match("VISTA")].toarray().squeeze(), [0.7, 1.2, 0.0]
        )
        # RNA feature
        assert np.allclose(
            sdata["table"].X[[6, 7, 24], sdata["table"].var_names.str.match("ACTG2")].squeeze(), [1, 0, 2]
        )

    else:
        assert ValueError(f"Unexpected dataset {dataset}")


# ── CLI JSON kwargs tests (no real data needed) ───────────────────────────────


@pytest.mark.parametrize(
    "kwarg_name",
    ["--imread-kwargs", "--image-models-kwargs", "--labels-models-kwargs"],
)
def test_cli_xenium_invalid_json_rejected(runner: CliRunner, tmp_path: Path, kwarg_name: str) -> None:
    """Invalid JSON for any kwargs option must produce a non-zero exit and a clear error."""
    result = runner.invoke(
        xenium_wrapper,
        [
            "--input",
            str(tmp_path),
            "--output",
            str(tmp_path / "out.zarr"),
            kwarg_name,
            "not-valid-json{",
        ],
    )
    assert result.exit_code != 0
    assert "Invalid JSON" in result.output


@pytest.mark.parametrize(
    ("kwarg_name", "kwarg_param"),
    [
        ("--imread-kwargs", "imread_kwargs"),
        ("--image-models-kwargs", "image_models_kwargs"),
        ("--labels-models-kwargs", "labels_models_kwargs"),
    ],
)
def test_cli_xenium_valid_json_forwarded(
    runner: CliRunner, tmp_path: Path, mocker: MockerFixture, kwarg_name: str, kwarg_param: str
) -> None:
    """Valid JSON kwargs must be parsed and forwarded to the xenium reader as a dict."""
    mock_xenium = mocker.patch("spatialdata_io.readers.xenium.xenium")
    mock_xenium.return_value = mocker.MagicMock()
    result = runner.invoke(
        xenium_wrapper,
        [
            "--input",
            str(tmp_path),
            "--output",
            str(tmp_path / "out.zarr"),
            kwarg_name,
            '{"chunks": 512}',
        ],
    )
    assert result.exit_code == 0, result.output
    call_kwargs = mock_xenium.call_args.kwargs
    assert call_kwargs[kwarg_param] == {"chunks": 512}
