"""Train from scratch like `patternenhancer train`; without --config the default recipe of this task:
python train.py --output DIR [--config NAME] [--trainer.max_epochs=1 ...]"""
import sys

from patternenhancer.Bridge.cli import main

DEFAULT = "reconresnet-paper-varden1d"

if __name__ == "__main__":
    argv = sys.argv[1:]
    main(["train", *([] if any(a.startswith("--config") for a in argv) else ["--config", DEFAULT]), *argv])
