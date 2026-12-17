"""Every published weight gives the same output through the original class and through the port."""
import os
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

HUB = Path(os.environ.get("PATTERNENHANCER_LEGACY_WEIGHTS", "/nonexistent"))
RECONRESNETS = sorted(HUB.glob("NCC1701_ReconResNet2D_*"))


@pytest.mark.slow
@pytest.mark.legacy
@pytest.mark.parametrize("folder", RECONRESNETS, ids=lambda p: p.name[22:])
def test_reconresnet_weight(legacy, folder, tmp_path):
    from patternenhancer.Bridge.Registry import load_engine
    from patternenhancer.Transporter.legacy_hub import convert_repository

    engine, _ = load_engine(convert_repository(folder, tmp_path).path)

    legacy("NCC1701")
    from Bridge.WarpDrives.ReconResNet.ReconResNet import ResNet

    original = ResNet(**engine.hparams.arch_args).eval()
    original.load_state_dict({k.removeprefix("model."): v for k, v in load_file(folder / "model.safetensors").items()})
    x = torch.rand(1, 1, 64, 64, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        assert (original(x) - engine.net(x)).abs().max() < 1e-5
