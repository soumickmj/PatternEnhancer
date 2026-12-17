"""Entry engine, as in NCC1701: `Engine(config).engage()`. A config is a list of LightningCLI arguments."""
import inspect
import json
import subprocess
from pathlib import Path

import torch
import yaml
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.cli import LightningCLI

from patternenhancer import ROOT
from patternenhancer.Bridge.AuxiliaryEngines.ReconEngine import ReconEngine
from patternenhancer.Bridge.cli import read_recipe
from patternenhancer.Bridge.Registry import Setting, WeightCard, get_arch, load_engine, save_weight
from patternenhancer.Engineering.datasets.datamodule import ReconData
from patternenhancer.Engineering.peft import adapter_state, apply_method, load_adapted, merge

# how a network sees its input: goes with the weights, not with the new recipe
INHERITED = ("norm", "window", "representation")


class _CLI(LightningCLI):
    def add_arguments_to_parser(self, parser):
        parser.add_argument("--recipe", type=dict, default={}, help="status, setting, paper, notes")


def _setting(given, config):
    """`--recipe='{"setting": {"params": {"spokes": 30}}}'` changes those parameters of the recipe's setting; with any other
    axis in it, it is the whole setting."""
    if not given or set(given) != {"params"}:
        return given
    head = yaml.safe_load(Path(config.removeprefix("--config=")).read_text())["recipe"]["setting"]
    return {**head, "params": {**head.get("params", {}), **given["params"]}}


class Engine:
    """Trains as `config` says: ["--config=<recipe file>", *overrides].

    output: this folder becomes a weight folder (weights of the best validation loss, or the last ones without validation,
        and a card). Checkpoints, logs and the resolved config are in its subfolder `run`; calling again with the same
        arguments continues an interrupted run from there. Without `output` no weight is written.
    parent: weight id or folder to fine-tune. Its arch and arch_args replace those of the recipe, and so do its `norm`,
        `window` and `representation` unless an override sets them.
    method: see Engineering/peft/methods.py, or "self-supervised": full, with the engine's `self_supervised` switched on. The result is merged; `keep_adapter` also writes the folder `adapter`.
    adapt: for a network that is not exactly the parent's: {"arch_args": changes, "reinit": [layers that start afresh],
        "inflate": "mean" or "centre"}, see Engineering/peft/adapt.py.
    weight_id: id of the new card; by default <arch>/<name of the output folder>.
    """

    def __init__(self, config, output=None, parent=None, method=None, adapt=None, weight_id="", keep_adapter=False):
        self.config, self.output = [str(a) for a in config], Path(output) if output else None
        self.parent, self.method, self.adapt = parent, dict(method or {"type": "full"}), dict(adapt or {})
        self.peft = {**self.method, "type": "full"} if self.method["type"] == "self-supervised" else self.method
        self.weight_id, self.keep_adapter = weight_id, keep_adapter
        if unknown := self.adapt.keys() - {"arch_args", "reinit", "inflate"}:
            raise ValueError(f"unknown key {', '.join(sorted(unknown))} in the adapt block")
        if keep_adapter and self.method["type"] in ("full", "self-supervised"):
            raise ValueError("full fine-tuning has no adapter to keep")

    def engage(self, run=True):
        """Train; returns the LightningCLI, with .model, .datamodule and .trainer."""
        torch.set_float32_matmul_precision("high")
        args, defaults = self.config, {}
        if self.output:
            if (self.output / "model.safetensors").exists():
                raise FileExistsError(f"{self.output} already holds a finished weight")
            checkpoints = self.output.resolve() / "run" / "checkpoints"
            checkpoint = ModelCheckpoint(checkpoints, save_last=True)
            defaults = {"default_root_dir": str(checkpoints.parent), "callbacks": [checkpoint]}
        if self.parent:
            start, parent = load_engine(self.parent)
            args = self._inherit(args, start.hparams)
            if self.method["type"] == "self-supervised" and not any(a.startswith("--model.self_supervised") for a in args) \
                    and not read_recipe(self.config[0].removeprefix("--config="))["model"].get("self_supervised"):
                args = [*args, '--model.self_supervised={"type": "auto"}']
        recipe = Path(self.config[0].removeprefix("--config="))
        if base := (yaml.safe_load(recipe.read_text()).get("recipe") or {}).get("base"):
            args = [f"--config={recipe.parent / base}", *args]  # read first, so the recipe overrides it
        cli = _CLI(ReconEngine, ReconData, args=args, run=False, seed_everything_default=1701, trainer_defaults=defaults,
                   save_config_kwargs={"overwrite": True})
        card = self._card(cli, parent if self.parent else None) if self.output else None
        if card and run:
            made_of = {k: card.to_dict().get(k) for k in ("setting", "data", "recipe", "parent", "method")}
            # the card has no full paths, and /site_a/train and /site_b/train are not the same data
            made_of = json.dumps({**made_of, "train": str(cli.config.data.train)}, default=str)
            record = checkpoints.parent / "card.json"
            if (checkpoints / "last.ckpt").exists() and record.exists() and record.read_text() != made_of:
                raise ValueError(f"{self.output} holds an interrupted run of something else ({record}): choose another output")
            record.parent.mkdir(parents=True, exist_ok=True)
            record.write_text(made_of)
        if self.parent:
            fresh = load_adapted(cli.model.net, start.net.state_dict(), self.adapt.get("reinit", ()), self.adapt.get("inflate"))
            if fresh:
                self.peft["train"] = [*self.peft.get("train", []), *fresh]
            total = sum(p.numel() for p in cli.model.net.parameters())  # before an adapter adds its own
            trainable = apply_method(cli.model.net, self.peft)
            print(f"{self.method['type']}: trains {trainable} parameters, the network has {total}")
        if not run:
            return cli
        last = None
        if self.output:
            checkpoint.monitor = "val_loss" if cli.config.data.val else None
            last = checkpoints / "last.ckpt"
        cli.trainer.fit(cli.model, cli.datamodule, ckpt_path=last if last and last.exists() else None)
        if self.output:
            if cli.trainer.is_global_zero:
                self._export(cli.model, checkpoint, card)
            cli.trainer.strategy.barrier()  # the next stage of a chain reads the folder
        return cli

    def _inherit(self, args, parent):
        # other input channels mean another view of the data: then the recipe says which
        keys = [k for k in INHERITED if k != "representation" or "in_channels" not in self.adapt.get("arch_args", {})]
        kept = [f"--model.{k}={parent[k] if isinstance(parent[k], str) else json.dumps(parent[k])}" for k in keys]
        arch_args = {**(parent["arch_args"] or {}), **self.adapt.get("arch_args", {})}
        return [args[0], *kept, *args[1:], f"--model.arch={parent['arch']}", f"--model.arch_args={json.dumps(arch_args)}"]

    def _card(self, cli, parent):
        """Made before the training, so that what is missing is known at once."""
        arch = get_arch(cli.model.hparams.arch)[0].name
        setting = _setting(cli.config.recipe.get("setting"), self.config[0]) or (parent and parent.setting.to_dict())
        if not setting:
            raise ValueError("the card needs the task: give the config a head `recipe: {status: ..., setting: ...}`")
        changed = [a for a in self.config[1:] if a.startswith(("--model.pattern", "--model.physics"))]
        if changed and not any(a.startswith("--recipe") for a in self.config):
            raise ValueError(f"{changed[0]} is not what the recipe's setting says, and the card would be wrong: describe the new "
                             "setting too, with --recipe='{\"setting\": {...}}'")
        name = self.weight_id or self.output.resolve().name
        card = WeightCard(id=name if "/" in name else f"{arch}/{name}", arch=arch, setting=Setting.from_dict(setting),
                          data=_describe(cli.config.data.train), recipe=Path(self.config[0].removeprefix("--config=")).stem,
                          commit=_commit(), method=self.method["type"] if parent else "scratch",
                          licence=parent.licence if parent else "")  # ShareAlike and non-commercial terms pass on
        if parent:
            if card.id == parent.id:
                raise ValueError(f"the new weight needs another id than its parent {parent.id}")
            card.parent = f"{parent.id}@{parent.sha256[:12]}"
        return card

    def _export(self, model, checkpoint, card):
        if checkpoint.monitor and checkpoint.best_model_path:
            best = torch.load(checkpoint.best_model_path, map_location="cpu", weights_only=True)
            model.net.load_state_dict({k.removeprefix("net."): v for k, v in best["state_dict"].items()})
            card.metrics = {"val_loss": round(float(checkpoint.best_model_score), 6)}
        state = merge(model.net)
        if broken := [k for k, v in state.items() if not v.isfinite().all()]:
            last = self.output / "run" / "checkpoints" / "last.ckpt"
            if last.exists():  # the same command again would continue from it
                last.replace(last.with_name("diverged.ckpt"))
            raise ValueError(f"the training diverged, {broken[0]} is not finite: no weight was written. The same command now starts "
                             "again from the beginning; give it a lower learning rate")
        names = inspect.signature(ReconEngine.__init__).parameters.keys()
        config = {k: v for k, v in model.hparams.items() if k in names}  # LightningCLI adds keys of its own
        if self.keep_adapter:
            adapter = WeightCard(**{**vars(card), "id": f"{card.id}-adapter"})
            save_weight(self.output / "adapter", adapter_state(model.net),
                        {**config, "adapter": {"method": self.method, "adapt": self.adapt}}, adapter)
        save_weight(self.output, state, config, card)
        print(f"{card.id}: {self.output}")


def _describe(dataset):
    """A dataset config as text for the card, without the site's folders."""
    def name(value):
        if isinstance(value, (list, tuple)):
            return [name(v) for v in value]
        return Path(value).name if isinstance(value, str) else value

    dataset = dict(dataset or {})
    return f"{dataset.pop('type', 'no data')}({', '.join(f'{k}={name(v)}' for k, v in dataset.items())})"


def _commit():
    """Empty outside a git checkout (container, wheel) and before the first commit."""
    try:
        return subprocess.run(["git", "-C", ROOT, "describe", "--always", "--dirty", "--abbrev=12"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""
