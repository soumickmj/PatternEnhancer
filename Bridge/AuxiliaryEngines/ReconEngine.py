"""The one LightningModule: reconstruction, super-resolution, denoising, dynamic and motion correction."""
import warnings
from typing import Any

import lightning as L
import torch
from pytorch_msssim import ssim

from patternenhancer.Bridge.Registry import get_arch
from patternenhancer.Engineering import dc as data_consistency
from patternenhancer.Engineering.datasets.norm import Normaliser
from patternenhancer.Engineering.losses import build_loss
from patternenhancer.Engineering.losses.self_supervised import build_self_supervised
from patternenhancer.Engineering.physics import build_physics
from patternenhancer.Engineering.physics.base import to_channels, to_complex
from patternenhancer.Engineering.simulate import Simulator
from patternenhancer.Engineering.simulate.motion import MotionSimulator


def _simulator(physics, pattern, *args):
    if pattern and pattern["type"] == "motion":
        if physics:
            raise ValueError("the motion simulator gives a corrupted image, not measurements: leave `physics` out")
        return MotionSimulator(**{k: v for k, v in pattern.items() if k != "type"})
    return Simulator(build_physics(physics), pattern, *args) if physics else None


def _join(out, image):
    """(real, imaginary) channels -> complex, if `out` has two channels for each one of `image`."""
    return to_complex(out.float()) if not out.is_complex() and out.shape[1] == 2 * image.shape[1] else out


class ReconEngine(L.LightningModule):
    """Args:
        arch: name in the registry (or a legacy NCC1701 modelID), with `arch_args`.
        physics: operator config {"type": ..., **args}; None for plain image pairs.
        pattern, noise, fine, legacy, phase, coils: simulation on the device, when the batch has no `y` and no `x0` (see
            Simulator). The pattern {"type": "motion", ...} selects MotionSimulator, which needs no `physics`.
        loss: name or {"type": ..., **args}. It sees complex images if the network returns them, otherwise the channels.
        self_supervised: {"type": "ssdu", "noise2inverse" or "auto" (what fits the operator), ...} trains on the measurements
            alone, with the loss of that method instead of `loss`; see Engineering/losses/self_supervised.py.
        scheduler: {"type": <torch.optim.lr_scheduler class>, **args}, stepped per epoch.
        norm, window: see Normaliser.
        representation: what the network sees of a complex image: "magnitude", "channels" (real, imaginary) or "complex",
            which leaves it alone. The truth takes the form of the network's output: complex, two channels or magnitude.
        init: "xavier" re-initialises every convolution (uniform, zero bias), as the Beyond Nyquist paper did; None keeps the
            network's own initialisation.
        dc: data consistency after the network at test time only, where there are measurements: None, "hard" or "soft".
    """

    def __init__(self, arch: str, arch_args: dict[str, Any] | None = None, physics: dict[str, Any] | None = None,
                 pattern: dict[str, Any] | None = None, noise: dict[str, Any] | None = None, fine: float = 2.0,
                 legacy: bool = False, loss: str | dict[str, Any] = "l1", lr: float = 1e-4, optimiser: str = "Adam",
                 optimiser_args: dict[str, Any] | None = None, scheduler: dict[str, Any] | None = None, norm: str = "input",
                 window: tuple[float, float] | None = None, representation: str = "magnitude",
                 dc: str | None = None, phase: dict[str, Any] | None = None, coils: dict[str, Any] | None = None,
                 self_supervised: dict[str, Any] | None = None, init: str | None = None):
        super().__init__()
        self.save_hyperparameters()
        if representation not in ("magnitude", "channels", "complex"):
            raise ValueError(f"representation={representation!r} is not magnitude, channels or complex")
        entry, defaults = get_arch(arch)
        self.needs_physics = entry.capability.needs_physics
        self.net = entry.factory(**{**defaults, **(arch_args or {})})
        if init == "xavier":
            for module in self.net.modules():
                if isinstance(module, torch.nn.modules.conv._ConvNd):
                    torch.nn.init.xavier_uniform_(module.weight)
                    if module.bias is not None:
                        torch.nn.init.zeros_(module.bias)
        elif init:
            raise ValueError(f"init={init!r}: only xavier is known")
        self.simulator = _simulator(physics, pattern, noise, fine, legacy, phase, coils)
        self.loss = build_loss(loss)
        self.self_supervised = build_self_supervised(self_supervised, self.physics) if self_supervised else None
        self.norm = Normaliser(norm, window)
        self._spacing_checked = False

    @property
    def physics(self):
        return self.simulator.physics if self.simulator else None

    def represent(self, x):
        """A complex image as the network wants it; a real one as it is."""
        if not x.is_complex() or self.hparams.representation == "complex":
            return x
        return x.abs() if self.hparams.representation == "magnitude" else to_channels(x)

    def _seeds(self, batch):
        epoch = self.current_epoch + 1 if self.training else 0  # a new mask and new noise in every epoch
        return [int(s) * 1_000_003 + epoch for s in batch["meta"]["seed"]]

    def _check_spacing(self, batch):
        """The lengths in a CT operator are mm: a wrong pixel size gives line integrals that are wrong by the same factor."""
        spacing = batch.get("meta", {}).get("spacing")
        if self._spacing_checked or spacing is None or not (self.hparams.physics or {}).get("type", "").startswith("ct-"):
            return
        assumed, found = self.physics.pixel_spacing, spacing[:, -2:].float()
        if ((found / assumed - 1).abs() > 0.05).any():
            self._spacing_checked = True
            warnings.warn(f"the images have pixels of {found[0].tolist()} mm, but the operator assumes {assumed} mm for all of them: "
                          "set model.physics.pixel_spacing, or resample the images", stacklevel=2)

    def measure(self, batch):
        """Complete the batch: simulate if there is only the truth, otherwise set the operator's parameters and make the
        initial image. A low-resolution image from a scanner comes as `lr`; the operator turns it into measurements."""
        self._check_spacing(batch)
        if self.simulator and not batch.keys() & {"y", "x0", "lr"}:
            batch = {**batch, **self.simulator(batch["x"], self._seeds(batch), batch.get("params"))}
        elif self.physics is not None:
            self.physics.update(**batch.get("params", {}))
            if batch.get("y") is None and batch.get("lr") is not None:
                batch = {**batch, "y": self.physics.encode(batch["lr"])}
            if "x0" not in batch:
                batch = {**batch, "x0": self.physics.init(batch["y"])}
        return batch

    def forward(self, batch):
        """Returns (output, aux, normalised batch, normaliser state); the output is in the network's units."""
        batch, state = self.norm.apply(self.measure(batch), self.physics)
        x0 = self.represent(batch["x0"])
        if batch.get("prior") is not None:
            x0 = torch.cat([x0, self.represent(batch["prior"])], 1)
        out = self.net(x0, y=batch["y"], physics=self.physics) if self.needs_physics else self.net(x0)
        out, aux = out if isinstance(out, tuple) else (out, None)
        # strided networks round an odd size up, at the end of each axis (a network that enlarges gives at least twice the size)
        out = out[(..., *(slice(n if m < 2 * n else m) for n, m in zip(x0.shape[2:], out.shape[2:])))]
        return out, aux, batch, state

    def image(self, out, batch, state):
        """The network's output in physical units, complex if it came as (real, imaginary) channels."""
        out = self.norm.undo(out, state)
        return _join(out, batch["x0"]) if batch["x0"].is_complex() else out

    def _phased(self, out, batch):
        """A magnitude image with the phase of x0, for the samples whose measurements it explains better."""
        if out.is_complex() or not batch["x0"].is_complex():
            return out
        phased, y = torch.polar(out.float(), batch["x0"].angle().float()), batch["y"].flatten(1)
        images = [out.to(phased.dtype), phased]
        fit = [(p.conj() * y).real.sum(1) / p.norm(dim=1).clamp_min(1e-12) for p in (self.physics.A(i).flatten(1) for i in images)]
        return torch.where((fit[1] > fit[0]).view(-1, *[1] * (out.ndim - 1)), phased, images[0])

    def _measured_scale(self, out, batch):
        """Least-squares factor a of y = a A(out), per sample; one for all slices of a subject if `meta` has volume maxima.

        shortcut: a magnitude image gets its phase from x0 (`_phased`), which aliasing disturbs a little; "channels" has its own.
        """
        predicted, y, meta = self.physics.A(self._phased(out, batch)).flatten(1), batch["y"].flatten(1), batch.get("meta", {})
        fit, energy = (predicted.conj() * y).real.sum(1), predicted.abs().square().sum(1)
        if "subject" in meta and meta.keys() & {"x_max", "x0_max"}:
            subjects = list(meta["subject"])
            same = torch.tensor([[a == b for b in subjects] for a in subjects], device=fit.device, dtype=fit.dtype)
            fit, energy = same @ fit, same @ energy
        return (fit / energy.clamp_min(1e-12)).view(-1, *[1] * (out.ndim - 1))

    def reconstruct(self, batch):
        """Image in physical units, with data consistency if asked for.

        With norm "legacy" the network answers in units of the truth's maximum, which nobody knows here: the measurements
        give the scale, or without them the maximum of x0 stands in for it.
        """
        batch = self.measure(batch)
        out, _, inputs, state = self(batch)
        if self.norm.mode == "legacy" and self.physics is not None and batch.get("y") is not None:
            state = (0.0, self._measured_scale(self.image(out, inputs, (0.0, 1.0)), batch))
        out = self.image(out, inputs, state)
        if self.hparams.dc and batch.get("y") is not None:
            out = data_consistency.MODES[self.hparams.dc](self._phased(out, batch), batch["y"], self.physics)
            if out.is_complex() and self.hparams.representation == "magnitude":
                out = out.abs()
        return out

    def _supervised(self, batch):
        """Loss, output and truth."""
        out, aux, batch, state = self(batch)
        x = batch["x"]
        if out.is_complex():
            target = x.to(out.dtype)
        elif out.shape[1] == 2 * x.shape[1]:
            target = to_channels(x.to(torch.cfloat))
        else:
            target = x.abs() if x.is_complex() else x
        out = self.norm.target_space(out if out.is_complex() else out.float(), state)
        with torch.autocast(out.device.type, enabled=False):  # the variances in SSIM vanish in half precision
            loss = self.loss(out, target)
            if aux is not None:
                # auxiliary outputs stay in the network's units
                loss = loss + self.net.aux_loss(aux, target / state[1] if self.norm.mode == "input" else target, self.loss)
        return loss, _join(out, x), _join(target, x)

    def on_train_epoch_start(self):
        dataset = getattr(self.trainer.train_dataloader, "dataset", None)
        if hasattr(dataset, "set_epoch"):  # random patches move from epoch to epoch
            dataset.set_epoch(self.current_epoch)

    def training_step(self, batch, _):
        batch = self.measure(batch)
        loss = self.self_supervised(self, batch, self._seeds(batch)) if self.self_supervised else self._supervised(batch)[0]
        self.log("train_loss", loss, prog_bar=True, batch_size=len(batch["x0"]))
        return loss

    def validation_step(self, batch, _):
        batch = self.measure(batch)
        if not self.self_supervised or "x" in batch:
            loss, out, target = self._supervised(batch)
            if min(out.shape[2:]) >= 11:  # the SSIM window
                out, target = out.abs().float(), target.abs().float()
                peak = target.amax().clamp_min(1e-12)  # attenuation is far below 1
                with torch.autocast(out.device.type, enabled=False):
                    score = ssim(out / peak, target / peak, data_range=1.0)
                self.log("val_ssim", score, prog_bar=True, batch_size=len(out), sync_dist=True)
        if self.self_supervised:
            loss = self.self_supervised(self, batch, self._seeds(batch))
        self.log("val_loss", loss, prog_bar=True, batch_size=len(batch["x0"]), sync_dist=True)

    def on_save_checkpoint(self, checkpoint):
        """Only the network: the operator's buffers belong to the last batch and would not fit the next one."""
        checkpoint["state_dict"] = {k: v for k, v in checkpoint["state_dict"].items() if k.startswith("net.")}

    def on_load_checkpoint(self, checkpoint):
        rest = {k: v for k, v in self.state_dict().items() if not k.startswith("net.")}
        checkpoint["state_dict"] = {**rest, **checkpoint["state_dict"]}

    def configure_optimizers(self):
        h = self.hparams
        params = [p for p in self.net.parameters() if p.requires_grad]
        optimiser = getattr(torch.optim, h.optimiser)(params, lr=h.lr, **(h.optimiser_args or {}))
        if not h.scheduler:
            return optimiser
        config = dict(h.scheduler)
        scheduler = getattr(torch.optim.lr_scheduler, config.pop("type"))(optimiser, **config)
        return {"optimizer": optimiser, "lr_scheduler": {"scheduler": scheduler, "monitor": "val_loss"}}
