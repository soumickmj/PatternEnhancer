"""Circular cone-beam CT on ASTRA (GPLv3: an optional extra, imported only when the operator is built). Geometry as in ct.py."""
import math
import weakref

import torch
from deepinv.physics import TomographyWithAstra

from .base import register_operator
from .ct import Linear, TomographyBase, apodised_ramp, filter_detector


@register_operator("ct-cone")
class ConeBeam(TomographyBase):
    """x (B, C, D, H, W) in 1/mm -> line integrals (B, C, rows, views, columns), flat detector. CUDA only.

    ASTRA projects along rays and back-projects per voxel, so `A_adjoint`, which is also the gradient of `A`, is not the exact
    transpose. Measured for pd-unet-cone, relative mismatch of <Ax, y> and <x, A*y>: 3e-5 for non-negative data, 5e-3 for
    smooth zero-mean data, 1.5 for white noise (what `relative_adjoint_error` uses), so do not run long CG or LSQR with it.
    `backproject` is FDK, without Parker weights for arcs below 360 degrees. Only tested on a single GPU.
    """

    def _setup(self, img_size, n_detectors, source_distance, detector_distance, angles=None, n_angles=None, arc=360,
               pixel_spacing=1.0, detector_spacing=1.0, filter="hann"):
        try:
            import astra  # noqa: F401
        except ImportError as e:
            raise ImportError("ct-cone needs astra-toolbox (GPLv3): pip install patternenhancer[cone]") from e
        self.img_size, self.n_detectors, self.pixel_spacing = tuple(img_size), tuple(n_detectors), pixel_spacing
        if not isinstance(detector_spacing, (tuple, list)):
            detector_spacing = (detector_spacing, detector_spacing)
        self._astra = {
            "img_size": self.img_size, "n_detector_pixels": self.n_detectors, "pixel_spacing": pixel_spacing,
            "detector_spacing": tuple(detector_spacing), "geometry_type": "conebeam", "normalize": False,
            "geometry_parameters": {"source_radius": source_distance, "detector_radius": detector_distance},
        }
        v, u = ((torch.arange(n) - (n - 1) / 2) * d for n, d in zip(self.n_detectors, detector_spacing))
        distance = source_distance + detector_distance
        cosine = distance / torch.sqrt(distance ** 2 + u ** 2 + v[:, None] ** 2)
        self.register_buffer("cosine", cosine[:, None], persistent=False)
        self.register_buffer("response", apodised_ramp(self.n_detectors[1], filter), persistent=False)
        # ASTRA back-projects with voxel volume / (pixel area at the axis) * D^2/U^2: keep only the last factor
        dv, du = (d * source_distance / distance for d in detector_spacing)
        self.fdk_scale = math.pi * dv / pixel_spacing ** 3
        self._set_angles(angles, n_angles, arc)
        self._build()

    def _build(self):
        """One ASTRA projector for all samples, or one per sample if their angles differ."""
        import astra

        self.projectors = [TomographyWithAstra(angles=a, device="cuda", **self._astra) for a in self.angles.cpu()]
        for p in self.projectors:  # DeepInverse never frees them, and simulation builds new ones for every batch
            transform = p.xray_transform
            weakref.finalize(transform, astra.projector3d.delete, transform._astra_projector_id).atexit = False

    def update(self, **params):
        before = self.angles
        super().update(**params)
        if not torch.equal(before, self.angles):
            self._build()

    def _maps(self):
        """The projection pair for the angles of this call: update() may come before the backward pass."""
        projectors, cosine = self.projectors, self.cosine

        def run(name, x):
            x = x.float().contiguous()
            if len(projectors) == 1:
                return getattr(projectors[0], name)(x)
            return torch.cat([getattr(p, name)(x[i:i + 1]) for i, p in enumerate(projectors)])

        # the ray density across an oblique ray is 1/cos higher, which ASTRA's back-projection leaves out
        return (lambda x: run("A", x)), (lambda y: run("A_adjoint", y / cosine))

    def _measured(self, y):
        return self._check(y, (self.n_detectors[0], self.angles.shape[1], self.n_detectors[1]))

    def A(self, x, **kwargs):
        forward, adjoint = self._maps()
        return Linear.apply(self._check(x, self.img_size), forward, adjoint)

    def A_adjoint(self, y, **kwargs):
        forward, adjoint = self._maps()
        return Linear.apply(self._measured(y), adjoint, forward)

    def backproject(self, y):
        y = self._measured(y) * self.cosine
        # in blocks of rows: the padded spectra of all projections together take about 1 GB per channel
        q = torch.cat([filter_detector(rows, self.response, -1) for rows in y.split(32, 2)], 2)
        return self.A_adjoint(q * self.cosine * (self.fdk_scale / self.angles.shape[1]))
