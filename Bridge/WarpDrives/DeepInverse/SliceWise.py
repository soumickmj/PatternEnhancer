"""2D ReconResNet on the coronal slices of a volume: through-plane super-resolution at the price of a 2D network."""
from patternenhancer.Bridge.Registry import Capability, register
from patternenhancer.Bridge.WarpDrives.ReconResNet.ReconResNet import ReconResNet

from ._common import stack, unstack


@register("reconresnet-slicewise", Capability(task=("sr", "denoise"), dim=("3d",), memory="low"),
          paper="10.1016/j.compbiomed.2022.105321")
class SliceWiseReconResNet(ReconResNet):
    """Same layers and parameter names as the 2D `reconresnet`, whose weights it loads. It takes the same 3D patches as the 3D
    models, so that the comparison is on the same data. `plane`: the axis across the slices, -2 coronal, -1 sagittal."""

    def __init__(self, plane=-2, **kwargs):
        super().__init__(**kwargs)
        self.plane = plane

    def forward(self, x):
        return stack(super().forward(unstack(x, self.plane)), self.plane, len(x))
