import nibabel as nib
import numpy as np
import torch

from . import Volume, register_format


@register_format("nifti", lambda p: p.name.lower().endswith((".nii", ".nii.gz")))
def nifti():
    def read(path):
        image = nib.load(path)
        data = torch.from_numpy(np.ascontiguousarray(np.moveaxis(np.asarray(image.dataobj), 2, 0)))
        if not data.is_complex():
            data = data.float()
        if data.ndim == 4:  # (D, H, W, T)
            data = data.movedim(-1, 0)
        h, w, d = (float(z) for z in image.header.get_zooms()[:3])
        subject = path.name.removesuffix(".gz").removesuffix(".nii")
        return Volume(data, image.affine, (d, h, w), meta={"subject": subject}, source=image.header)

    def write(volume, path):
        if not path.name.endswith((".nii", ".nii.gz")):
            path = path / f"{volume.meta['subject']}.nii.gz"
        if path.exists():
            raise FileExistsError(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = volume.data.movedim(0, -1) if volume.data.ndim == 4 else volume.data
        data = np.moveaxis(data.cpu().numpy(), 0, 2)
        header = volume.source.copy() if volume.source is not None else None
        if header is not None:
            header.set_data_dtype(data.dtype)
            header.set_slope_inter(1, 0)
        nib.save(nib.Nifti1Image(data, volume.affine, header), path)
        return path

    return read, write
