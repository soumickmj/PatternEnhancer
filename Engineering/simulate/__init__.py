def __getattr__(name):  # lazily: `patternenhancer --help` imports this package for its command, and must not import torch
    if name == "Simulator":
        from .simulator import Simulator

        return Simulator
    raise AttributeError(name)
