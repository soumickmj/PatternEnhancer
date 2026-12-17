import sys

from patternenhancer.utils.discover import import_all

LOSSES = {}


def register_loss(name):
    def wrap(factory):
        LOSSES[name] = factory
        return factory

    return wrap


def build_loss(config):
    """`config` is a name or {"type": <name>, **constructor arguments}. A loss is called as loss(out, target)."""
    import_all(sys.modules[__name__])
    config = {"type": config} if isinstance(config, str) else dict(config)
    name = config.pop("type")
    if name not in LOSSES:
        raise KeyError(f"unknown loss {name!r}; known: {', '.join(sorted(LOSSES))}")
    return LOSSES[name](**config)
