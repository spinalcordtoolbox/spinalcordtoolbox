# pytest unit tests for sct_crop_image

import pytest
import logging

import numpy as np

from spinalcordtoolbox.image import Image
from spinalcordtoolbox.scripts import sct_crop_image
from spinalcordtoolbox.utils.sys import sct_test_path

logger = logging.getLogger(__name__)


@pytest.mark.sct_testing
@pytest.mark.parametrize("path_in,path_out,remaining_args,expected_dim", [
    (sct_test_path('t2', 't2.nii.gz'), 't2_crop_xyz.nii', [
        '-xmin', '1',
        '-xmax', '-3',
        '-ymin', '2',
        '-ymax', '10',
    ], (57, 9, 52)),
    (sct_test_path('t2', 't2.nii.gz'), 't2_crop_mask.nii', [
        '-m', sct_test_path('t2', 't2_seg-manual.nii.gz'),
    ], (11, 55, 13)),
    (sct_test_path('t2', 't2.nii.gz'), 't2_crop_ref.nii', [
        '-ref', sct_test_path('mt', 'mt0.nii.gz'),
    ], (37, 55, 34)),
    (sct_test_path('t2', 't2.nii.gz'), 't2_crop_dilate_xyz.nii', [
        '-dilate', '0x1x2',
        '-xmin', '1',
        '-xmax', '-3',
        '-ymin', '2',
        '-ymax', '10',
    ], (57, 11, 52)),
    (sct_test_path('t2', 't2.nii.gz'), 't2_crop_dilate_mask.nii', [
        '-dilate', '3',
        '-m', sct_test_path('t2', 't2_seg-manual.nii.gz'),
    ], (17, 55, 19)),
    (sct_test_path('t2', 't2.nii.gz'), 't2_crop_dilate_ref.nii', [
        '-dilate', '100',
        '-ref', sct_test_path('mt', 'mt0.nii.gz'),
    ], (60, 55, 52)),
])
def test_sct_crop_image_output_has_expected_dimensions(path_in, path_out, remaining_args, expected_dim):
    """Run the CLI script and verify cropped image has the expected dimensions."""
    sct_crop_image.main(argv=['-i', path_in, '-o', path_out] + remaining_args)
    # The last 5 dimension values [nt, px, py, pz, pt] should remain the same, so grab them from the input image
    expected_dim += Image(path_in).dim[3:8]
    assert Image(path_out).dim == expected_dim


@pytest.mark.sct_testing
def test_sct_crop_image_dl_crop(tmp_path):
    """Run the detector (sc-crop) and check that the cropped image is smaller than the input but contains the cord."""
    path_in = sct_test_path('t2', 't2.nii.gz')
    path_out = str(tmp_path / 't2_crop_dl.nii.gz')
    # The detected box is tight (no padding), so keep a small margin around it
    sct_crop_image.main(argv=['-i', path_in, '-o', path_out, '-dl-crop', 'sc', '-dilate', '2', '-b', '0'])
    im_in, im_out = Image(path_in), Image(path_out)
    # With `-b 0`, the output keeps the input grid, so the crop can be compared to the manual segmentation voxelwise
    assert im_out.dim == im_in.dim
    is_kept = im_out.data != 0
    assert np.count_nonzero(is_kept) < np.count_nonzero(im_in.data)
    assert np.all(is_kept[Image(sct_test_path('t2', 't2_seg-manual.nii.gz')).data > 0])


@pytest.mark.sct_testing
def test_sct_crop_image_permissive_qform(tmp_path):
    """
    Check that we can load an image with a slightly bad qform.
    (That is, an image where the sum-of-squares the of the
    b, c, d quaternions is slightly larger than 1.)
    """
    # Prepare the image
    im = Image(sct_test_path('t2', 't2.nii.gz'))
    im.header['quatern_b'] = 1.0
    im.header['quatern_c'] = 0.0
    im.header['quatern_d'] = 0.9e-3
    im.save(tmp_path / 'bad_quaternion.nii.gz')
    # Try cropping it
    sct_crop_image.main(argv=[
        '-i', str(tmp_path / 'bad_quaternion.nii.gz'),
        '-o', str(tmp_path / 'cropped.nii.gz'),
        ])
    Image(str(tmp_path / 'cropped.nii.gz'))
    # We're happy if no exceptions are raised
