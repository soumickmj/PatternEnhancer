import pytest
import torch

from patternenhancer.Bridge.Registry import build_model


@pytest.mark.parametrize("kwargs", [
    {}, {"is3D": True}, {"upinterp_algo": "sinc"}, {"upinterp_algo": "bilinear", "out_act": "relu"},
    {"post_interp_convtrans": True, "do_batchnorm": True, "is_replicatepad": 1},
    *({"forwardV": v} for v in range(1, 6))])
def test_port_equals_original(legacy, kwargs):
    legacy("NCC1701")
    from Bridge.WarpDrives.ReconResNet.ReconResNet import ResNet

    small = {"res_blocks": 2, "starting_nfeatures": 4 if not kwargs.get("forwardV") else 4, **kwargs}
    original, port = ResNet(**small).eval(), build_model("0", **small).eval()
    port.load_state_dict(original.state_dict())
    size = (16, 16, 16) if kwargs.get("is3D") else ((35, 30) if kwargs.get("post_interp_convtrans") else (32, 36))
    x = torch.rand(1, 1, *size)
    with torch.no_grad():
        assert torch.equal(original(x), port(x)) or (original(x) - port(x)).abs().max() < 1e-5
