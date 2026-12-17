"""Find, verify, load and save weight folders."""
import errno
import json
import re
import sys
from pathlib import Path

from huggingface_hub import snapshot_download
from huggingface_hub.errors import GatedRepoError, LocalEntryNotFoundError
from safetensors.torch import load_file, save_file

from .cards import LOCK_FILE, WeightCard, local_cards, read_card, sha256, weight_cards, weight_roots


def _download(path, name):
    """hf://<repo>[@<revision>] -> local folder. Repositories in the old format are converted on the way."""
    from huggingface_hub import constants

    from patternenhancer.Transporter.legacy_hub import KINDS, convert_repository

    if constants.HF_HUB_OFFLINE:
        raise FileNotFoundError(f"{name} is not in this image and downloads are off (HF_HUB_OFFLINE=1)")
    repo, _, revision = path.removeprefix("hf://").partition("@")
    cache = weight_roots()[-1]
    print(f"{name}: first use, downloading from huggingface.co/{repo} to {cache}", file=sys.stderr)
    old_format = repo.split("/")[-1].startswith(tuple(KINDS))
    target = cache.parent / "legacy_hub" / repo if old_format else cache / name
    try:
        target.mkdir(parents=True, exist_ok=True)
        folder = snapshot_download(repo, revision=revision or None, local_dir=target)
    except GatedRepoError:
        raise SystemExit(f"{name}: the owner of huggingface.co/{repo} asks you to accept terms first. Log in there, press the "
                         "button, then set HF_TOKEN to a token of that account and repeat the command") from None
    except Exception as error:
        # by name: the class comes from the HTTP library, which changes with the version of huggingface_hub
        if isinstance(error, LocalEntryNotFoundError) or type(error).__name__ in ("ConnectError", "ConnectTimeout", "ReadTimeout"):
            raise SystemExit(f"{name}: huggingface.co cannot be reached. Run this once where there is internet and keep the cache "
                             f"({cache.parent}), or use the full container image, which has every weight inside") from None
        if isinstance(error, (PermissionError, FileExistsError)) or getattr(error, "errno", None) in (errno.EROFS, errno.ENOSPC, errno.EDQUOT):
            raise SystemExit(f"{name}: cannot write to {cache} ({error.strerror}): set PATTERNENHANCER_CACHE to a folder with space "
                             "(in a container: one that is bound)") from None
        raise
    return convert_repository(folder, cache / name, repo.split("/")[-1], revision or None).path if old_format else folder


def _beside(folder):
    """{id: card} of the weights next to a weight folder or one level above it: the other stages of a chain, or the weight
    an adapter was stored with."""
    files = [f for up in reversed(Path(folder).resolve().parents[:2]) for f in up.glob("*/model.safetensors")] if folder else []
    return {card.id: card for card in map(read_card, (f.parent for f in files)) if card}


def find_card(weight, near=None):
    """Card of a weight folder, hf://<repo>@<revision>, id or id@version. `near`: a weight folder, see `_beside`."""
    weight = str(weight)
    if weight.startswith("hf://"):
        return WeightCard.read(_download(weight, weight.removeprefix("hf://")))
    if (Path(weight) / "model.safetensors").is_file():
        return WeightCard.read(weight)
    name, _, version = weight.partition("@")
    found = [cards[name] for cards in (_beside(near), weight_cards()) if name in cards]
    found += [card for card in local_cards() if card.id == name]  # the other folders that have it
    if not found:
        raise KeyError(f"unknown weight {name!r}: see `patternenhancer list`, give its folder, or add the folder that holds it to "
                       "PATTERNENHANCER_WEIGHTS_PATH")
    if version:  # 12 digits are how cards name their parent
        if not re.fullmatch("[0-9a-f]{6,64}", version.lower()):
            raise ValueError(f"{weight}: after @ comes the start of the SHA-256 of the weight, at least 6 hexadecimal digits")
        found = [card for card in found if card.sha256.startswith(version.lower())]
        if not found:
            raise ValueError(f"{name} is here, but not the version with hash {version}")
    elif len({card.sha256 for card in found}) > 1:
        print(f"warning: there are different weights called {name}; taking {found[0].path}. To choose another, give its folder "
              f"or {name}@<hash>: " + ", ".join(sorted({f"{c.sha256[:12]} in {c.path}" for c in found})), file=sys.stderr)
    return found[0]


def locked():
    """{id: lock entry}: what a released weight must hash to, whatever a folder on disk says about itself."""
    return {e["card"]["id"]: e for e in json.loads(LOCK_FILE.read_text())["weights"]} if LOCK_FILE.is_file() else {}


def resolve(weight, near=None):
    """`find_card` with a verified local folder; downloads only `hf://` entries. The hash of a weight in the lock file is the
    one in the lock file; any other weight needs the hash of its card. `config.json` is checked when the lock file has its hash."""
    card = find_card(weight, near)
    if card.path.startswith("hf://"):
        card.path = _download(card.path, card.id)
    entry = locked().get(card.id, {})
    want = entry.get("sha256") or card.sha256
    if not want:
        raise ValueError(f"{card.id}: neither the card nor the lock file has a SHA-256; refusing to load an unverified weight")
    found = sha256(Path(card.path) / "model.safetensors")
    if found != want:
        raise ValueError(f"{card.id}: model.safetensors has hash {found}, expected {want}")
    if (want_config := entry.get("config_sha256")) and (found := sha256(Path(card.path) / "config.json")) != want_config:
        raise ValueError(f"{card.id}: config.json has hash {found}, the lock file says {want_config}")
    return card


def lineage(weight):
    """The weight (id or folder) and its ancestors, newest first."""
    chain = [find_card(weight)]
    while chain[-1].parent:
        parent = find_card(chain[-1].parent, near=chain[-1].path)
        if parent.id in (card.id for card in chain):
            raise ValueError(f"{parent.id} is its own ancestor")
        chain.append(parent)
    return chain


def load_engine(weight, near=None):
    """(engine in eval mode, card). An adapter is merged into its parent, which must be available."""
    from patternenhancer.Bridge.AuxiliaryEngines.ReconEngine import ReconEngine

    card = resolve(weight, near)
    config = json.loads((Path(card.path) / "config.json").read_text())
    state = load_file(Path(card.path) / "model.safetensors")
    adapter = config.pop("adapter", None)
    config, loss = {**config, "loss": "l1"}, config.get("loss", "l1")  # a training loss may need files of another machine
    engine = ReconEngine(**config)
    engine.hparams.loss = loss
    if adapter:
        from patternenhancer.Engineering.peft import apply_method, load_adapted, load_adapter, merge

        parent, _ = load_engine(card.parent, near=card.path)
        adapted = ReconEngine(**config).net
        load_adapted(adapted, parent.net.state_dict(), adapter["adapt"].get("reinit", ()), adapter["adapt"].get("inflate"))
        apply_method(adapted, adapter["method"])
        load_adapter(adapted, state)
        state = merge(adapted)
    engine.net.load_state_dict(state)
    return engine.eval(), card


def save_weight(folder, state_dict, config, card, body=""):
    """Write the three files of a weight folder; fills in the card's hash."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    partial = folder / "model.partial"
    # clone: safetensors refuses tensors that share memory
    save_file({k: v.detach().cpu().contiguous().clone() for k, v in state_dict.items()}, partial)
    (folder / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    card.sha256 = sha256(partial)
    card.write(folder, body)
    partial.replace(folder / "model.safetensors")  # last: a folder with this file is complete
    card.path = str(folder)
    return card
