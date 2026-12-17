"""`patternenhancer finetune` and `patternenhancer chain`: new weights from existing ones. The work is done in MainEngine.py."""
import json
from pathlib import Path

import yaml

from patternenhancer.Bridge.cli import command, recipe_path

METHODS = ("full", "partial", "norm", "lora", "dora", "ia3", "loha", "lokr", "oft", "self-supervised")
STAGE_KEYS = {"stage", "config", "setting", "data", "method", "adapt", "overrides", "id", "keep_adapter"}


def key_values(pairs):
    """["a=1", "b=[x, y]"] -> {"a": 1, "b": ["x", "y"]}"""
    if wrong := [p for p in pairs if "=" not in p]:
        raise SystemExit(f"{wrong[0]!r} is not KEY=VALUE")
    return {k: yaml.safe_load(v) for k, v in (p.split("=", 1) for p in pairs)}


def read_yaml(path):
    return yaml.safe_load(Path(path).read_text())


@command("finetune", "adapt a weight to another setting or data set")
def finetune(args):
    from patternenhancer.Bridge.MainEngine import Engine

    method = {"type": args.method, **key_values(args.method_args)}
    if args.rank is not None:
        method["rank"] = args.rank
    adapt = read_yaml(args.adapt) if args.adapt else {}
    Engine([f"--config={recipe_path(args.config)}", *args.overrides], args.output, args.weight, method,
           adapt.get("adapt", adapt), args.id, args.keep_adapter).engage()


def _finetune_arguments(p):
    p.add_argument("--weight", required=True, help="parent: weight id or folder")
    p.add_argument("--config", required=True, help="recipe name or YAML file of the new setting")
    p.add_argument("--method", choices=METHODS, default="full", help="self-supervised: full fine-tuning on measurements without "
                   "ground truth; by default with the method that fits the operator (else --model.self_supervised.type)")
    p.add_argument("--rank", type=int, help="of lora, dora, loha, lokr (default 8) and oft")
    p.add_argument("--method-args", nargs="+", default=[], metavar="KEY=VALUE",
                   help="for example layers=[resblocks] conv_transpose=train share_iterations=true alpha=16")
    p.add_argument("--adapt", help="YAML file: {arch_args: {in_channels: 2}, reinit: [layers], inflate: mean|centre}")
    p.add_argument("--output", required=True, help="folder of the new weight; the same command continues an interrupted run")
    p.add_argument("--id", default="", help="id of the new weight; default <arch>/<output folder>")
    p.add_argument("--keep-adapter", action="store_true", help="also write the adapter alone, to <output>/adapter")
    p.epilog = "Any other option goes to LightningCLI, for example --trainer.max_epochs=5 or --model.lr=1e-5."
    p.set_defaults(overrides=[])


finetune.arguments = _finetune_arguments


def _choose_recipe(stage, arch, previous):
    """`config` (name or file), or the one recipe of this architecture for `setting`, or that of the stage before."""
    from patternenhancer.Bridge.Registry import Setting, recipes

    if "config" in stage:
        return Path(recipe_path(stage["config"]))
    if "setting" not in stage:
        if previous is None:
            raise SystemExit("the first stage needs `config` or `setting`")
        return previous
    wanted = Setting.from_dict(stage["setting"])
    fits = [r for r in recipes().values() if arch in (None, r.arch) and r.setting.matches(wanted)]
    if len(fits) != 1:
        raise SystemExit(f"{len(fits)} recipes{f' of {arch}' if arch else ''} fit {wanted.to_dict()} "
                         f"({', '.join(r.name for r in fits)}): name one with `config`")
    return fits[0].path


def plan_chain(path, overrides=()):
    """[(folder name, Engine arguments)] of a chain file, checked completely before anything runs."""
    from patternenhancer.Bridge.Registry import get_arch
    from patternenhancer.Bridge.Registry.weights import find_card

    stages = read_yaml(path)["chain"]
    init = stages.pop(0)["init"] if "init" in stages[0] else None
    arch = find_card(init).arch if init else None
    recipe, plan = None, []
    for i, stage in enumerate(stages, 1):
        kind = stage.get("stage")
        if unknown := stage.keys() - STAGE_KEYS:
            raise SystemExit(f"stage {i}: unknown key {', '.join(sorted(unknown))}")
        if kind != ("finetune" if init or i > 1 else "train"):
            raise SystemExit(f"stage {i} is {kind!r}: a chain starts with `init: <weight>` or `stage: train`, and goes on with "
                             "`stage: finetune`")
        recipe = _choose_recipe(stage, arch, recipe)
        arch = arch or get_arch(read_yaml(recipe)["model"]["arch"])[0].name
        data = stage.get("data") or {}
        if isinstance(data, str):
            data = read_yaml(Path(path).parent / data)
        method = stage.get("method", "full")
        method = {"type": method} if isinstance(method, str) else dict(method)
        method["type"] = method["type"].removesuffix("-tuning")
        if method["type"] not in METHODS:
            raise SystemExit(f"stage {i}: unknown method {method['type']!r}; known: {', '.join(METHODS)}")
        config = [f"--config={recipe}", *(f"--data.{k}={json.dumps(v)}" for k, v in data.items()),
                  *stage.get("overrides", []), *overrides]
        plan.append((f"{i:02d}-{kind}", {"config": config, "method": method, "adapt": stage.get("adapt"),
                                         "weight_id": stage.get("id", ""), "keep_adapter": stage.get("keep_adapter", False)}))
    return init, plan


@command("chain", "run several training stages, each from the weight of the one before")
def chain(args):
    """Every stage writes <output>/<number>-<stage>; `patternenhancer lineage <that folder>` walks the cards back."""
    from patternenhancer.Bridge.MainEngine import Engine
    from patternenhancer.Bridge.Registry import resolve
    from patternenhancer.Bridge.Registry.cards import sha256

    parent, plan = plan_chain(args.config, args.overrides)
    output = Path(args.output).resolve()
    for name, stage in plan:
        folder = output / name
        stage["weight_id"] = stage["weight_id"] or f"{output.name}-{name}"
        # what the stage was made of: a finished or half-finished one is only reused for exactly the same thing
        made_of = {**stage, "parent": resolve(parent).sha256 if parent else None,
                   "recipe_sha256": sha256(stage["config"][0].removeprefix("--config="))}
        made_of = json.dumps(made_of, indent=2) + "\n"
        record = folder / "run" / "stage.json"
        if record.exists() and record.read_text() != made_of:
            raise SystemExit(f"{folder} was started with another config or parent ({record}): choose another --output, or "
                             "remove this stage and the later ones")
        if (folder / "model.safetensors").exists():
            print(f"{name}: finished before, skipped")
        else:
            record.parent.mkdir(parents=True, exist_ok=True)
            record.write_text(made_of)
            Engine(output=folder, parent=parent, **stage).engage()
        parent = folder


def _chain_arguments(p):
    p.add_argument("--config", required=True, help="YAML file: {chain: [{init: <weight>}, {stage: finetune, config: <recipe>, "
                   "method: {type: lora, rank: 8}}, ...]}; `setting` instead of `config` finds the recipe, `data` replaces its data")
    p.add_argument("--output", required=True, help="folder; finished stages in it are skipped")
    p.epilog = "Any other option goes to LightningCLI in every stage, for example --trainer.max_epochs=5."
    p.set_defaults(overrides=[])


chain.arguments = _chain_arguments
