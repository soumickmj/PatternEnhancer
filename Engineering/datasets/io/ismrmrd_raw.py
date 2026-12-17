"""ISMRMRD raw data (the optional `ismrmrd` package, imported only when a file is read) -> Volume.

Volume.data is the coil-combined (root-sum-of-squares) magnitude, (slices, H, W). `extra` holds the measurements:
  Cartesian 2D multi-slice: y (slices, coils, H, W) k-space with the readout oversampling removed, mask (H, W) of the
  acquired lines. Averages are averaged. 3D Cartesian and several repetitions/contrasts are refused.
  Radial (any stored trajectory): y (slices, coils, points), om (points, 2) in [-pi, pi] with columns (H, W), spoke after
  spoke like Cargo/masks; the image is a ramp-weighted adjoint NUFFT.
A noise scan, when present, prewhitens the data (cov = N N^H / n, y <- L^-1 y with L L^H = cov). The whole file is read
into memory (shortcut: fine for the sizes used here, stream the acquisitions to go further).
"""
import xml.etree.ElementTree as ET

import h5py
import numpy as np
import torch

from ...physics.fft import centre_crop, fftc, ifftc
from . import Volume, register_format


def _accepts(path):
    if not (path.is_file() and path.suffix.lower() in (".h5", ".hdf5", ".mrd") and h5py.is_hdf5(path)):
        return False
    with h5py.File(path, "r") as f:
        return "dataset" in f and "data" in f["dataset"] and "xml" in f["dataset"]


def _header(text):
    root = ET.fromstring(text)

    def size(space, d):
        node = root.find(f"{{*}}encoding/{{*}}{space}/{{*}}matrixSize/{{*}}{d}")
        return int(node.text)

    trajectory = root.find("{*}encoding/{*}trajectory").text.lower()
    return {s: [size(s, d) for d in "xyz"] for s in ("encodedSpace", "reconSpace")}, trajectory


@register_format("ismrmrd", _accepts)
def ismrmrd_raw():
    def read(path):
        import ismrmrd

        dataset = ismrmrd.Dataset(str(path), "dataset", create_if_needed=False)
        try:
            space, trajectory = _header(dataset.read_xml_header())
            acquisitions = [dataset.read_acquisition(i) for i in range(dataset.number_of_acquisitions())]
        finally:
            dataset.close()
        skip = [ismrmrd.ACQ_IS_NAVIGATION_DATA, ismrmrd.ACQ_IS_PHASECORR_DATA, ismrmrd.ACQ_IS_DUMMYSCAN_DATA]
        noise = [a for a in acquisitions if a.is_flag_set(ismrmrd.ACQ_IS_NOISE_MEASUREMENT)]
        imaging = [a for a in acquisitions if not a.is_flag_set(ismrmrd.ACQ_IS_NOISE_MEASUREMENT) and not any(a.is_flag_set(f) for f in skip)
                   and (a.is_flag_set(ismrmrd.ACQ_IS_PARALLEL_CALIBRATION_AND_IMAGING) or not a.is_flag_set(ismrmrd.ACQ_IS_PARALLEL_CALIBRATION))]
        if len({(a.idx.repetition, a.idx.contrast, a.idx.set, a.idx.phase) for a in imaging}) > 1:
            raise ValueError(f"{path}: several repetitions/contrasts/phases; split the file first")
        whiten = None
        if noise:
            samples = torch.from_numpy(np.concatenate([a.data for a in noise], axis=1)).to(torch.cfloat)
            whiten = torch.linalg.inv(torch.linalg.cholesky(samples @ samples.mH / samples.shape[1]))
        data = lambda a: torch.from_numpy(a.data).to(torch.cfloat) if whiten is None else whiten @ torch.from_numpy(a.data).to(torch.cfloat)  # noqa: E731
        slices = sorted({a.idx.slice for a in imaging})
        meta = {"subject": path.stem, "trajectory": trajectory, "prewhitened": whiten is not None}
        nx_rec, ny_rec = space["reconSpace"][:2]
        if trajectory != "cartesian":
            om, y = _radial(imaging, data, slices, nx_rec, path)
            from torchkbnufft import KbNufftAdjoint

            ramp = om.norm(dim=1)
            image = KbNufftAdjoint(im_size=(ny_rec, nx_rec))(y * ramp, om.T)
            return Volume(image.abs().square().sum(1).sqrt(), np.eye(4), (1.0, 1.0, 1.0), meta=meta, extra={"y": y, "om": om})
        nx, ny, nz = space["encodedSpace"]
        if nz > 1:
            raise ValueError(f"{path}: 3D Cartesian acquisition (encoded z = {nz}) is not supported")
        coils = imaging[0].data.shape[0]
        y, count = torch.zeros(len(slices), coils, ny, nx, dtype=torch.cfloat), torch.zeros(len(slices), ny)
        for a in imaging:
            if a.data.shape[1] != nx or not 0 <= a.idx.kspace_encode_step_1 < ny:
                raise ValueError(f"{path}: acquisition with {a.data.shape[1]} samples, line {a.idx.kspace_encode_step_1}; "
                                 f"the header says {nx} x {ny}")
            s, line = slices.index(a.idx.slice), a.idx.kspace_encode_step_1
            y[s, :, line] += data(a)
            count[s, line] += 1
        y = y / count.clamp_min(1)[:, None, :, None]
        if nx_rec < nx:  # readout oversampling: crop in image space along the readout
            y = fftc(centre_crop(ifftc(y, dim=(-1,)), (nx_rec,), dim=(-1,)), dim=(-1,))
        mask = (count.sum(0) > 0)[:, None].expand(ny, y.shape[-1]).clone()
        image = ifftc(y).abs().square().sum(1).sqrt()
        return Volume(image, np.eye(4), (1.0, 1.0, 1.0), meta=meta, extra={"y": y, "mask": mask})

    def write(volume, path):
        raise NotImplementedError("ISMRMRD raw files are read only")

    return read, write


def _radial(imaging, data, slices, matrix, path):
    spokes = {s: sorted((a for a in imaging if a.idx.slice == s), key=lambda a: a.scan_counter) for s in slices}
    if len({len(v) for v in spokes.values()}) != 1:
        raise ValueError(f"{path}: slices have different numbers of spokes")
    first = spokes[slices[0]]
    if any(a.traj.size == 0 for a in first):
        raise ValueError(f"{path}: acquisitions without a stored trajectory")
    om = torch.from_numpy(np.concatenate([a.traj[:, :2] for a in first])).float()
    y = torch.stack([torch.cat([data(a) for a in spokes[s]], dim=1) for s in slices])
    # ISMRMRD stores (kx, ky) in cycles per FOV; ours is (H, W) = (ky, kx) in radians per pixel
    return om.flip(1) * 2 * torch.pi / matrix, y
