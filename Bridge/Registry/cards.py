"""Weight cards (YAML front matter of README.md), recipes (LightningCLI YAML) and the lock file.

A weight is a folder: `model.safetensors`, `config.json` (arguments of ReconEngine) and `README.md` (the card).
"""
import hashlib
import json
import os
import sys
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import yaml

from patternenhancer import ROOT

from .setting import Setting

LOCK_FILE = ROOT / "Cargo" / "weights.lock.json"
RECIPE_STATUS = ("reproduces-paper", "tested", "experimental")


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@dataclass
class WeightCard:
    id: str  # <architecture>/<modality>-<task>-<dim>-<setting>-<dataset>
    arch: str
    setting: Setting
    data: str = ""
    split: str = ""
    metrics: dict = field(default_factory=dict)
    licence: str = ""
    recipe: str = ""
    commit: str = ""
    sha256: str = ""
    parent: str = ""  # id of the weight this one started from
    method: str = ""  # scratch | full | lora | ...
    source: str = ""  # where the original checkpoint came from
    notes: str = ""
    path: str = ""  # local folder, or hf://<repo>@<revision>; never written to the card

    @classmethod
    def from_dict(cls, d):
        known = {f.name for f in fields(cls)}
        d = {k: v for k, v in d.items() if k in known}
        return cls(**{**d, "setting": Setting.from_dict(d.get("setting"))})

    def to_dict(self):
        d = {**asdict(self), "setting": self.setting.to_dict()}
        d.pop("path")
        return {k: v for k, v in d.items() if v not in ("", {}, None)}

    @classmethod
    def read(cls, folder):
        text = (Path(folder) / "README.md").read_text()
        _, front, _ = text.split("---\n", 2)
        return cls.from_dict({**yaml.safe_load(front)["patternenhancer"], "path": str(folder)})

    def write(self, folder, body=""):
        """`license` and `tags` are for the Hugging Face page; ours sits under the `patternenhancer` key."""
        tags = ["patternenhancer", self.arch, *(v for v in (self.setting.modality, self.setting.task) if v)]
        front = yaml.safe_dump({"license": self.licence.lower() or "other", "tags": tags, "patternenhancer": self.to_dict()},
                               sort_keys=False)
        body = body or f"# {self.id}\n\nResearch use only. Not a medical device.\n"
        (Path(folder) / "README.md").write_text(f"---\n{front}---\n\n{body}")


def weight_roots():
    """Folders scanned for weights: baked into the image, site-local, and the download cache."""
    roots = [os.environ.get("PATTERNENHANCER_WEIGHTS", ""), *os.environ.get("PATTERNENHANCER_WEIGHTS_PATH", "").split(os.pathsep)]
    cache = Path(os.environ.get("PATTERNENHANCER_CACHE", Path.home() / ".cache" / "patternenhancer")) / "weights"
    return [Path(r) for r in roots if r] + [cache]


def weight_cards():
    """{id: card}; a local copy wins over the lock-file entry with the same id."""
    cards = {}
    if LOCK_FILE.is_file():
        for entry in json.loads(LOCK_FILE.read_text())["weights"]:
            card = WeightCard.from_dict(entry["card"])
            card.path = f"hf://{entry['repo']}@{entry['revision']}"
            cards[card.id] = card
    return cards | {card.id: card for card in local_cards()}


def read_card(folder):
    """The card of a weight folder; None, with a message, if it has none: one foreign folder must not stop every command."""
    try:
        return WeightCard.read(folder)
    except (OSError, KeyError, ValueError, TypeError) as error:
        print(f"{folder}: no weight card ({error!r}), skipped", file=sys.stderr)


def local_cards():
    """Every weight folder on this machine, also several with one id."""
    files = (file for root in weight_roots() for file in sorted(root.glob("**/model.safetensors")))
    return [card for card in map(read_card, (file.parent for file in files)) if card]


@dataclass
class Recipe:
    name: str
    status: str
    setting: Setting
    arch: str
    path: Path


def recipes():
    out = {}
    for path in sorted((ROOT / "executors").glob("*/recipes/*.yaml")):
        config = yaml.safe_load(path.read_text())
        head = config["recipe"]
        if head["status"] not in RECIPE_STATUS:
            raise ValueError(f"{path}: status must be one of {RECIPE_STATUS}")
        out[path.stem] = Recipe(path.stem, head["status"], Setting.from_dict(head["setting"]),
                                config["model"]["arch"], path)
    return out
