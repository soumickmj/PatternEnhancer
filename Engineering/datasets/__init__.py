import sys

from patternenhancer.utils.discover import import_all

DATASETS = {}


def register_dataset(name):
    def wrap(cls):
        DATASETS[name] = cls
        return cls

    return wrap


def build_dataset(config):
    """`config` is {"type": <name>, **constructor arguments}."""
    import_all(sys.modules[__name__])
    config = dict(config)
    name = config.pop("type")
    if name not in DATASETS:
        raise KeyError(f"unknown data set {name!r}; known: {', '.join(sorted(DATASETS))}")
    if name in ("measurements", "fastmri") and config.pop("augment", False):
        raise ValueError(f"{name} holds measurements, which do not turn with the image: augment is for slices, patches and pairs")
    return DATASETS[name](**config)
