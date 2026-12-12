"""
Convert one NIfTI CT volume to .pt: reorient to LPS, resample to 3 x 1 x 1 mm (z, y, x) with trilinear
interpolation, save as float16 HU next to the input.

    from data_operations.nifti_to_pt import nifti_to_pt
    pt_path = nifti_to_pt("volume.nii.gz")
"""

import numpy as np
import SimpleITK as sitk
import torch

TARGET_SPACING = (3.0, 1.0, 1.0)


def nifti_to_pt(nii_path):
    pt_path = nii_path.replace(".nii.gz", ".pt").replace(".nii", ".pt")

    orient_filter = sitk.DICOMOrientImageFilter()
    orient_filter.SetDesiredCoordinateOrientation("LPS")
    img = orient_filter.Execute(sitk.ReadImage(nii_path))
    spacing = img.GetSpacing()
    arr = sitk.GetArrayFromImage(img)

    # SimpleITK spacing is (x, y, z); the array is (D, H, W) = (z, y, x)
    size = (
        int(arr.shape[0] * spacing[2] / TARGET_SPACING[0]),
        int(arr.shape[1] * spacing[1] / TARGET_SPACING[1]),
        int(arr.shape[2] * spacing[0] / TARGET_SPACING[2]),
    )
    volume = torch.from_numpy(arr.astype(np.float32))[None, None]
    volume = torch.nn.functional.interpolate(volume, size=size, mode="trilinear").squeeze()

    torch.save({"volume": volume.to(torch.float16)}, pt_path)
    return pt_path
