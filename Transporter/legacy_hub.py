"""Convert the existing Hugging Face repositories (downloaded folders) to the PatternEnhancer weight format.

    python -m patternenhancer.Transporter.legacy_hub <downloaded repositories> <output folder>

What the cards say about masks comes from the repository names; their READMEs hold only a licence line.
"""
import json
import re
import sys
from pathlib import Path

from patternenhancer.Bridge.Registry import Setting, WeightCard

from .convert import convert

# name, description, anatomy, licence of weights trained on it (docs/licensing.md says why)
DATA = {
    "IXIT1Guys": ("ixit1guys", "IXI T1, Guy's Hospital (1.5T)", "brain", "CC-BY-SA-4.0"),
    "IXIT1HHGuys_BET": ("ixit1hhguys-bet", "IXI T1, Hammersmith (3T) and Guy's (1.5T), brain-extracted", "brain", "CC-BY-SA-4.0"),
    "IXIT1HH": ("ixit1hh", "IXI T1, Hammersmith Hospital (3T)", "brain", "CC-BY-SA-4.0"),
    "DS6MRA": ("ds6mra", "7T MRA-ToF dataset used in the DS6 paper", "brain vessels", "Apache-2.0"),
}
NOTE = "The mask is inferred from the repository name. No metric was published with the weight."


def reconresnet(name):
    data, slices, pattern = re.fullmatch(
        r"NCC1701_ReconResNet2D_(IXIT1HHGuys_BET|IXIT1Guys|IXIT1HH|DS6MRA)(_s60to90)?_(\w+)", name).groups()
    slug, dataset, anatomy, licence = DATA[data]
    mra = "MRA-" if data == "DS6MRA" else ""
    kind, number = re.fullmatch(r"(Radial|Uniform1D|Uniform|Varden1D|Varden2D)(\d+)s?", pattern).groups()
    params = {"anatomy": anatomy}
    if kind == "Radial":
        axes = {"sampling": "radial", "pattern": "golden-angle"}
        params |= {"spokes": int(number), "mask_file": f"{mra}RadialGA{number}sp" if mra else f"Radial{number}spGA"}
    else:
        axes = {"sampling": "cartesian", "pattern": "uniform" if "Uniform" in kind else kind.lower()}
        if kind == "Uniform1D":
            params |= {"step": int(number), "mask_file": "1DUniform4step28per"}
        else:
            legacy = f"{mra}{kind}{number}" if mra else f"{kind[-2:]}{kind[:-2]}{number}"
            params |= {"fraction": int(number) / 100, "mask_file": legacy}
    setting = Setting(modality="mri", task="recon", dim="2d", domain="image", dtype="real", coils="single",
                      params=params, **axes)
    slug += "-s60to90" if slices else ""
    card = WeightCard(id=f"reconresnet/mri-recon-2d-{pattern.lower()}-{slug}", arch="reconresnet", setting=setting,
                      data=dataset, split="slices 60 to 90" if slices else "whole volumes", licence=licence,
                      method="scratch", source=f"https://huggingface.co/soumickmj/{name}", notes=NOTE)
    size = [720, 720] if mra else [256, 256]
    physics = {"type": "nufft", "img_size": size, "legacy_dcf": "shifted" if mra else True} if kind == "Radial" else {
        "type": "cartesian", "img_size": size}
    return card, {"arch": "reconresnet", "norm": "legacy", "loss": "ssim", "physics": physics,
                  "pattern": {"type": "fixture", "name": params["mask_file"]}, "legacy": True}


def ftsrdyn(name):
    setting = Setting(modality="mri", task="sr", dim="3d", sampling="image", pattern="kspace-truncation", domain="image",
                      dtype="real", coils="single", params={"fraction": 0.0625, "anatomy": "abdomen"})
    card = WeightCard(id="unet3d/mri-sr-3d-centre6p25-chaos", arch="unet3d", setting=setting,
                      data="CHAOS T1 dual (in and opposed phase)", split="main training, before subject-specific fine-tuning",
                      licence="CC-BY-NC-SA-4.0", method="scratch", source=f"https://huggingface.co/soumickmj/{name}",
                      notes="Input: low-resolution volume interpolated trilinearly to the target grid, 3D patches of 24^3.")
    return card, {"arch": "unet3d", "norm": "legacy"}


KINDS = {
    "NCC1701_ReconResNet2D_": (reconresnet, "in_channels out_channels res_blocks starting_nfeatures updown_blocks "
                               "is_relu_leaky do_batchnorm res_drop_prob is_replicatepad out_act forwardV upinterp_algo "
                               "post_interp_convtrans is3D"),
    "FTSRDyn_UNet3D_CHAOS_": (ftsrdyn, "in_channels n_classes depth wf padding batch_norm up_mode dropout"),
}


def convert_repository(folder, target, name=None, revision=None):
    """One downloaded repository -> weight folder in `target`/<id>, or in `target` itself if `name` is given."""
    folder = Path(folder)
    describe, keys = next(v for k, v in KINDS.items() if (name or folder.name).startswith(k))
    card, config = describe(name or folder.name)
    if revision is None:  # huggingface_hub notes the commit of every file it downloads
        revision = (folder / ".cache/huggingface/download/config.json.metadata").read_text().split()[0]
    card.source += f"/tree/{revision}"
    legacy = json.loads((folder / "config.json").read_text())
    config["arch_args"] = {k: legacy[k] for k in keys.split()}
    return convert(folder / "model.safetensors", target if name else Path(target) / card.id, config, card)


def main(source, target):
    for prefix in KINDS:
        for folder in sorted(Path(source).glob(f"{prefix}*")):
            print(convert_repository(folder, target).id)


if __name__ == "__main__":
    main(*sys.argv[1:])
