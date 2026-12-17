"""Which weights, recipes and architectures fit a setting?"""
from dataclasses import dataclass

from .arch import architectures
from .cards import RECIPE_STATUS, recipes, weight_cards


@dataclass
class Answer:
    ready: list  # cards whose setting matches: run `infer`
    finetunable: list  # (distance, card), nearest first: run `finetune`
    recipes: list  # tested before experimental
    possible: list  # architectures that could do it but have no recipe: untested


def query(setting):
    cards = weight_cards().values()
    archs = architectures()
    ready = [c for c in cards if c.setting.matches(setting)]
    near = [(c.setting.distance(setting), c) for c in cards
            if c not in ready and c.arch in archs and archs[c.arch].capability.supports(setting)]
    found = [r for r in recipes().values() if r.setting.matches(setting)]
    found.sort(key=lambda r: RECIPE_STATUS.index(r.status))
    covered = {r.arch for r in found}
    possible = [a for a in archs.values() if a.capability.supports(setting) and a.name not in covered]
    return Answer(ready, sorted(near, key=lambda t: (t[0], t[1].id)), found, possible)

