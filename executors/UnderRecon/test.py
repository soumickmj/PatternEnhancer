"""`patternenhancer infer` on volumes, then `patternenhancer evaluate` against their ground truth. The weight must match the setting of the
recipe (default: that of this task): python test.py --weight W --input VOLUME... --gt GT --output DIR [--config NAME] [--force]"""
import argparse

import yaml

from patternenhancer.Bridge.cli import main, recipe_path

DEFAULT = "reconresnet-paper-varden1d"

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("weight", "gt", "output"):
        p.add_argument(f"--{name}", required=True)
    p.add_argument("--input", nargs="+", required=True)
    p.add_argument("--config", default=DEFAULT)
    args, rest = p.parse_known_args()
    with open(recipe_path(args.config)) as f:
        setting = yaml.safe_load(f)["recipe"]["setting"]
    flags = [f"--{k}={v}" for k, v in setting.items() if k != "params"]
    flags += [f"--param={k}={v}" for k, v in setting.get("params", {}).items()]
    main(["infer", "--weight", args.weight, "--input", *args.input, "--output", f"{args.output}/pred", *flags, *rest])
    main(["evaluate", "--pred", f"{args.output}/pred", "--gt", args.gt, "--output", f"{args.output}/metrics"])
