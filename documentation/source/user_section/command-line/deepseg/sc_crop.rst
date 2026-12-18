.. _sct_deepseg_sc_crop:

sc-crop: detection of the spinal cord and canal
===============================================

.. figure:: https://raw.githubusercontent.com/spinalcordtoolbox/doc-figures/refs/heads/master/sc_crop/example_sc_crop.png
  :align: center

  Examples of spinal canal detections (red box) across sites, contrasts, resolutions and pathologies.

``sc-crop`` is a lightweight detection model that finds the spinal cord and the spinal canal on each axial slice of an image, and combines the slice detections into a 3D box. The spinal cord usually occupies a small fraction of the image, so some ``sct_deepseg`` models first crop the image around this box, and only segment the cropped image. This makes the segmentation faster and lowers its memory use.

How it works
------------

.. figure:: https://raw.githubusercontent.com/spinalcordtoolbox/doc-figures/refs/heads/master/sc_crop/sc_crop_method.png
  :align: center

1. ``sc-crop`` detects the spinal cord or canal on each axial slice, and builds a 3D box around all the slice detections.
2. The box is enlarged by a margin, so that the structure is not truncated, and the image is cropped.
3. The segmentation model, which was trained on cropped images, is run on the cropped image. The prediction is then put back in the space of the original image.

The detector was trained on 9,060 MRI and CT images from 26 datasets, covering a wide range of contrasts, resolutions, spinal regions and pathologies. On CPU, cropping made the segmentation 8 to 14 times faster, and it reduced peak GPU memory by 2 to 4 times, with a comparable or better Dice score than models trained and run on full images.

Tasks using sc-crop
-------------------

The following tasks crop the image with ``sc-crop`` before segmentation:

- :ref:`sct_deepseg_spinalcord`
- :ref:`sct_deepseg_lesion_ms`

For these tasks, the crop box is saved next to the output segmentation (``*_cropbox.nii.gz``). It is also shown in the QC report (``-qc``) and in the FSLeyes command, so that you can check the crop.

- To adjust one or more faces of the crop box, use the ``-box-*`` options (e.g. ``-box-zmin``).
- To run the model on the full image instead, use ``-no-crop``. Note that the model was trained on cropped images, so it may perform worse on the full image.

Motion correction using sc-crop
-------------------------------

The deep learning-based motion correction (``-dl``) of :ref:`sct_dmri_moco` and :ref:`sct_fmri_moco` also uses ``sc-crop``. The spinal cord is detected on the first volume, and only the slices inside the detected box are corrected. If ``sc-crop`` fails to find the spinal cord, provide a mask with ``-m`` (e.g. a cylinder around the spinal cord created with :ref:`sct_create_mask`): the image is then cropped to the mask instead.

Using sc-crop on its own
------------------------

``sc-crop`` can also be used to crop any image around the spinal cord (``sc``) or the spinal canal (``canal``) with :ref:`sct_crop_image`. The detected box is tight, so use ``-dilate`` to keep a margin (in voxels) around it:

.. code::

   sct_crop_image -i input.nii.gz -dl-crop canal -dilate 5

The code and model of ``sc-crop`` are available at https://github.com/ivadomed/sc-crop.
