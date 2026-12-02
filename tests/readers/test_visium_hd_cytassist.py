import json
from pathlib import Path

import h5py
import numpy as np
import pytest
from PIL import Image
from spatialdata.transformations import get_transformation

from spatialdata_io._constants._constants import VisiumHDKeys as VK
from spatialdata_io.readers.visium_hd import visium_hd


@pytest.mark.parametrize("has_microscope_transform,projective", [(False, False), (True, False), (False, True)])
@pytest.mark.filterwarnings("ignore:No full resolution image found:UserWarning")
def test_cytassist_without_microscope_image(tmp_path: Path, has_microscope_transform: bool, projective: bool) -> None:
    cytassist_to_spot = np.array([[2, 0, 3], [0, 2, 4], [0, 0, 1]], dtype=float)
    if projective:
        cytassist_to_spot[2, 0] = 0.05
    spot_to_microscope = np.array([[1, 0, 5], [0, 1, 6], [0, 0, 1]], dtype=float)
    metadata = {
        VK.HD_LAYOUT_JSON: json.dumps({VK.FILE_FORMAT: "1.0", VK.TRANSFORM: np.eye(3).tolist()}),
        VK.TRANSFORM_MATRICES: {
            VK.CYTASSIST_COLROW_TO_SPOT_COLROW: cytassist_to_spot.tolist(),
            VK.SPOT_COLROW_TO_CYTASSIST_COLROW: np.linalg.inv(cytassist_to_spot).tolist(),
            VK.MICROSCOPE_COLROW_TO_SPOT_COLROW: (
                np.linalg.inv(spot_to_microscope).tolist() if has_microscope_transform else None
            ),
            VK.SPOT_COLROW_TO_MICROSCOPE_COLROW: spot_to_microscope.tolist() if has_microscope_transform else None,
        },
    }
    with h5py.File(tmp_path / VK.FEATURE_SLICE_FILE, "w") as f:
        f.attrs[VK.METADATA_JSON] = json.dumps(metadata)
    (tmp_path / VK.SCALEFACTORS_FILE).write_text(json.dumps({VK.SCALEFACTORS_LOWRES: 0.5, VK.SCALEFACTORS_HIRES: 1.0}))
    for name in (VK.IMAGE_HIRES_FILE, VK.IMAGE_LOWRES_FILE, VK.IMAGE_CYTASSIST):
        Image.new("RGB", (6, 5)).save(tmp_path / name)

    sdata = visium_hd(tmp_path, dataset_id="example", load_all_images=True, load_segmentations_only=True)
    image = sdata.images["example_cytassist_image"]
    transform = get_transformation(image, "example")
    expected = spot_to_microscope @ cytassist_to_spot if has_microscope_transform else cytassist_to_spot
    if projective:
        expected[2] = [0, 0, 1]
        assert (image.sizes["y"], image.sizes["x"]) == (4, 4)
    np.testing.assert_allclose(transform.to_affine_matrix(("x", "y"), ("x", "y")), expected)
