"""`patternenhancer weights add | lock | fetch | verify | push`: only `push --push` uploads anything."""
import json
import os
import re
import shutil
import tempfile
from pathlib import Path

from patternenhancer.Bridge.cli import command, read_recipe, recipe_path
from patternenhancer.Bridge.finetune import key_values
from patternenhancer.Bridge.Registry.cards import sha256

WEIGHT_FILES = ("config.json", "README.md", "model.safetensors")


def _root(args):
    """The weights root of the site: --root, or the first folder in PATTERNENHANCER_WEIGHTS_PATH."""
    root = args.root or os.environ.get("PATTERNENHANCER_WEIGHTS_PATH", "").split(os.pathsep)[0]
    if not root:
        raise SystemExit("give --root, or set PATTERNENHANCER_WEIGHTS_PATH")
    return Path(root)


def _phantom(recipe):
    """One batch of the recipe's own phantom, or of one that fits its operator."""
    from torch.utils.data import default_collate

    from patternenhancer.Engineering.datasets import build_dataset

    sets = [d for d in (recipe.get("data") or {}).values() if isinstance(d, dict) and d.get("type") == "phantom"]
    if not sets:
        size = (recipe["model"].get("physics") or {}).get("img_size")
        if not size:
            raise SystemExit("the recipe has neither phantom data nor an operator with img_size: the weight cannot be tried")
        sets = [{"type": "phantom", "size": size}]
    return default_collate([build_dataset(sets[0])[0]])


def add(args):
    """Convert, run once, write the card, and only then install."""
    import torch

    from patternenhancer.Bridge.Registry import Setting, WeightCard, get_arch, load_engine
    from patternenhancer.Transporter.convert import convert

    if not re.fullmatch(r"\w[\w.-]*/\w[\w.-]*", args.id):
        raise SystemExit(f"id {args.id!r} is not <architecture>/<name>")
    target = _root(args) / args.id
    if target.exists():
        raise SystemExit(f"{target} exists: choose another id, or remove it first")
    recipe_file = Path(recipe_path(args.recipe))
    recipe = read_recipe(recipe_file)
    arch = get_arch(args.arch)[0].name
    if get_arch(recipe["model"]["arch"])[0].name != arch:
        raise SystemExit(f"recipe {recipe_file.stem} is for {recipe['model']['arch']}, not for {args.arch}")
    config = {**recipe["model"], "arch": args.arch,
              "arch_args": {**(recipe["model"].get("arch_args") or {}), **key_values(args.arch_args)}}
    card = WeightCard(id=args.id, arch=arch, setting=Setting.from_dict(recipe["recipe"]["setting"]), data=args.data,
                      licence=args.licence, recipe=recipe_file.stem, split=args.split, method=args.method, parent=args.parent,
                      source=args.source, notes=args.notes)
    with tempfile.TemporaryDirectory() as folder:
        convert(args.checkpoint, folder, config, card)
        engine, _ = load_engine(folder)
        engine.to("cuda" if torch.cuda.is_available() else "cpu")
        with torch.inference_mode():
            out = engine.reconstruct(engine.transfer_batch_to_device(_phantom(recipe), engine.device, 0))
        if not out.isfinite().all():
            raise SystemExit("the weight gives NaN or infinity on the recipe's phantom: not installed")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(folder, target)
    print(f"{card.id}: {target}\nComplete the card in {target / 'README.md'}, then run `patternenhancer weights verify`.")


def _add_arguments(p):
    p.add_argument("checkpoint", help="Lightning, .pth.tar or safetensors file")
    p.add_argument("--arch", required=True, help="architecture, or legacy NCC1701 modelID")
    p.add_argument("--recipe", required=True, help="recipe (name or file) with the setting the weight was trained for")
    p.add_argument("--id", required=True, help="<architecture>/<modality>-<task>-<dim>-<setting>-<dataset>")
    p.add_argument("--data", required=True, help="training data, as text for the card")
    p.add_argument("--licence", required=True, help="of the weight; check the terms of the training data")
    p.add_argument("--arch-args", nargs="+", default=[], metavar="KEY=VALUE", help="where they differ from the recipe's")
    p.add_argument("--root", help="weights folder; default: the first one in PATTERNENHANCER_WEIGHTS_PATH")
    for name, text in {"split": "subjects or slices used", "method": "scratch, full, lora, ...", "parent": "weight it started from",
                       "source": "where the checkpoint came from", "notes": "anything else"}.items():
        p.add_argument(f"--{name}", default="", help=text)


def lock(args):
    """Write Cargo/weights.lock.json from a weights root. A weight that did not change keeps its repository and revision.

    Without --org, a weight converted from an old Hugging Face repository points to that repository and commit."""
    from patternenhancer.Bridge.Registry import cards
    from patternenhancer.Bridge.Registry.weights import find_card

    lock_file = json.loads(cards.LOCK_FILE.read_text()) if cards.LOCK_FILE.is_file() else {"weights": []}
    old = lock_file["weights"]
    old = {(entry["card"]["id"], entry["sha256"]): entry for entry in old}
    entries = []
    for file in sorted(_root(args).glob("**/model.safetensors")):
        card = find_card(file.parent)
        found = sha256(file)
        if card.sha256 and card.sha256 != found:
            raise SystemExit(f"{card.id}: model.safetensors has hash {found}, the card says {card.sha256}")
        card.sha256, config = found, sha256(file.with_name("config.json"))
        source = re.fullmatch(r"https://huggingface.co/(.+)/tree/(\w+)", card.source)
        if not args.org and not source:
            raise SystemExit(f"{card.id}: not from an old Hugging Face repository; say with --org where it will be")
        new = {"repo": source[1], "revision": source[2]} if not args.org else {
            "repo": f"{args.org}/{card.id.replace('/', '-')}", "revision": args.revision}
        before = new if not args.org else old.get((card.id, card.sha256), new)
        before = before if before.get("config_sha256", config) == config else new  # the old revision has the old config.json
        entries.append({"repo": before["repo"], "revision": before["revision"], "sha256": card.sha256, "config_sha256": config,
                        "card": card.to_dict()})
    if not entries:
        raise SystemExit(f"no weights in {_root(args)}")
    cards.LOCK_FILE.write_text(json.dumps({**lock_file, "weights": entries}, indent=2) + "\n")
    print(f"{len(entries)} weights in {cards.LOCK_FILE}")


def _lock_arguments(p):
    p.add_argument("--org", help="Hugging Face organisation or user of the repositories")
    p.add_argument("--revision", default="v1", help="tag or commit of new and changed weights")
    p.add_argument("--root", help="weights folder; default: the first one in PATTERNENHANCER_WEIGHTS_PATH")


def verify(args):
    """Hash of every local weight against its card and the lock file. Exit status 1 if one is wrong."""
    from patternenhancer.Bridge.Registry import cards, resolve

    wrong = 0
    for card in [c for c in cards.weight_cards().values() if c.path.startswith("hf://")] + cards.local_cards():
        state = "ok"
        if card.path.startswith("hf://"):
            state = "not downloaded"
        else:
            try:
                resolve(card.path)
            except ValueError as error:
                state = f"WRONG: {error}"
        wrong += state.startswith("WRONG")
        print(f"{card.id}  {state}")
    if wrong:
        raise SystemExit(1)


def fetch(args):
    """Copy every weight of the lock file into a folder, verified; for the container build and for sites without internet.

    `third-party/` in it holds the weights of other projects that `pretrained: true` uses. Set HF_HUB_CACHE to its `hub` and
    TORCH_HOME to its `torch` to use them offline."""
    from huggingface_hub import hf_hub_download
    from torch.hub import download_url_to_file

    from patternenhancer.Bridge.Registry import cards, resolve

    lock_file = json.loads(cards.LOCK_FILE.read_text())
    for item in lock_file.get("third_party", []):
        target = Path(args.output) / item["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        if item["source"].startswith("hf://"):
            repo, revision, name = re.fullmatch(r"hf://([^@]+)@(\w+)/(.+)", item["source"]).groups()
            shutil.copyfile(hf_hub_download(repo, name, revision=revision), target)
        else:
            download_url_to_file(item["source"], str(target), progress=False)
        if cards.sha256(target) != item["sha256"]:
            target.unlink()
            raise SystemExit(f"{item['source']}: not the file in the lock file")
        print(target)
    for entry in lock_file["weights"]:
        card = resolve(entry["card"]["id"])
        if card.sha256 != entry["sha256"]:
            raise SystemExit(f"{card.id}: the local weight in {card.path} is not the one in the lock file")
        target = Path(args.output) / card.id
        target.mkdir(parents=True, exist_ok=True)
        for name in WEIGHT_FILES:
            shutil.copyfile(Path(card.path) / name, target / name)
        print(target)


def push(args):
    """Show what would go to a Hugging Face repository. With --push it is uploaded, to a repository that is created private."""
    from patternenhancer.Bridge.Registry import resolve

    if not re.fullmatch(r"[\w.-]+/[\w.-]+", args.repo):
        raise SystemExit(f"--repo {args.repo!r} is not <organisation or user>/<name>")
    card = resolve(args.weight)
    print(f"{card.id}, SHA-256 {card.sha256[:12]}, licence {card.licence or 'MISSING on the card'} -> https://huggingface.co/{args.repo}")
    for name in WEIGHT_FILES:
        print(f"  {name}  {(Path(card.path) / name).stat().st_size} bytes")
    for name in WEIGHT_FILES[:2]:  # a recipe may name files of this site
        for found in re.findall(r"""(?<![\w:/.])/[\w.-]+/[^\s"',]+""", (Path(card.path) / name).read_text()):
            print(f"  look at this before publishing: {name} has the local path {found}")
    if not args.push:
        print("Nothing was uploaded. Check the licence and the terms of the training data, then add --push.")
        return
    if not card.licence:
        raise SystemExit("the card has no licence: nothing was uploaded")
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(args.repo, private=True, exist_ok=True)
    print(api.upload_folder(repo_id=args.repo, folder_path=card.path, allow_patterns=list(WEIGHT_FILES),
                            commit_message=f"{card.id} {card.sha256[:12]}"))


def _push_arguments(p):
    p.add_argument("weight", help="weight id or folder")
    p.add_argument("--repo", required=True, help="<organisation or user>/<name> on the Hugging Face Hub")
    p.add_argument("--push", action="store_true", help="really upload; without it only a list is printed")


@command("weights", "add a checkpoint, write the lock file, fetch, verify or publish weights")
def weights(args):
    args.action(args)


def _arguments(p):
    sub = p.add_subparsers(required=True, metavar="{add,lock,fetch,verify,push}")
    for action, arguments in ((add, _add_arguments), (lock, _lock_arguments), (fetch, lambda p: p.add_argument("output", help="folder to copy them to")),
                              (verify, lambda p: None), (push, _push_arguments)):
        q = sub.add_parser(action.__name__, help=action.__doc__.split(". ")[0], description=action.__doc__)
        arguments(q)
        q.set_defaults(action=action)


weights.arguments = _arguments
