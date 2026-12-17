"""Import every module of a package so that its decorators register."""
import importlib
import pkgutil


def import_all(package):
    for module in pkgutil.iter_modules(package.__path__):
        if not module.name.startswith("_"):
            importlib.import_module(f"{package.__name__}.{module.name}")
