"""Train/test splits over the 42 tasks.

Train tasks are the only ones the reviewers may see or write task profiles for.
Test tasks are scored once, with the library frozen.
"""
from dataclasses import asdict, dataclass, field
import math
from pathlib import Path
import random

import yaml

from .catalog import all_tasks, load_catalog

# AMP's corpora: seed0 practice, seed1 few-shot selection, seed2 reported results.
DEFAULT_CORPORA = {"learn": "robodojo-seed0", "gate": "robodojo-seed1", "test": "robodojo-seed2"}
DEFAULT_EPISODES = {"learn": 3, "gate": 5, "test": 10}


@dataclass
class Split:
    name: str
    strategy: str
    train: list
    test: list
    seed: int | None = None
    corpora: dict = field(default_factory=lambda: dict(DEFAULT_CORPORA))
    episodes: dict = field(default_factory=lambda: dict(DEFAULT_EPISODES))
    reserve: list = field(default_factory=list)      # ordered; added to train in later phases
    diagnostic: list = field(default_factory=list)   # held out like test, scored and reported separately
    excluded: list = field(default_factory=list)

    gate_layout_start: int = 0

    @property
    def held_out(self):
        """Tasks the learning loop must never see: test plus diagnostic."""
        return list(self.test) + list(self.diagnostic)

    def validate(self, catalog=None):
        known = set(all_tasks(catalog))
        groups = {"train": self.train, "test": self.test, "diagnostic": self.diagnostic,
                  "reserve": self.reserve, "excluded": self.excluded}
        unknown = set().union(*map(set, groups.values())) - known
        if unknown:
            raise ValueError(f"Unknown tasks: {sorted(unknown)}")
        names = list(groups)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                both = set(groups[a]) & set(groups[b])
                if both:
                    raise ValueError(f"Tasks in both {a} and {b}: {sorted(both)}")
        if not self.train or not self.test:
            raise ValueError("Train and test must both be non-empty")
        if len(self.train) != len(set(self.train)) or len(self.test) != len(set(self.test)):
            raise ValueError("A split lists a task twice")
        if set(self.corpora) != set(DEFAULT_CORPORA) or set(self.episodes) != set(DEFAULT_EPISODES):
            raise ValueError("corpora and episodes need exactly: learn, gate, test")
        if type(self.gate_layout_start) is not int or self.gate_layout_start < 0:
            raise ValueError("gate_layout_start must be a non-negative integer")
        if self.corpora["learn"] == self.corpora["gate"] and self.gate_layout_start < self.episodes["learn"]:
            raise ValueError("Learning and gate layouts overlap on the same train tasks")
        return self

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(yaml.safe_dump(asdict(self), sort_keys=False), encoding="utf-8")


def load_split(path, catalog=None):
    return Split(**yaml.safe_load(Path(path).read_text(encoding="utf-8"))).validate(catalog)


def explicit(name, train, test, catalog=None):
    return Split(name, "explicit", list(train), list(test)).validate(catalog)


def stratified(name, test_fraction, seed, catalog=None):
    """Hold out the same share of every category, so each dimension is tested."""
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1")
    catalog = catalog or load_catalog()
    rng = random.Random(seed)
    train, test = [], []
    for members in catalog.values():
        shuffled = sorted(members)
        rng.shuffle(shuffled)
        k = max(1, min(len(shuffled) - 1, math.ceil(len(shuffled) * test_fraction)))
        test += sorted(shuffled[:k])
        train += sorted(shuffled[k:])
    return Split(name, f"stratified:{test_fraction}", train, test, seed).validate(catalog)


def holdout_category(name, category, catalog=None):
    """Test on one whole capability dimension the library never practiced."""
    catalog = catalog or load_catalog()
    if category not in catalog:
        raise ValueError(f"Unknown category {category}; choose from {list(catalog)}")
    train = [task for cat, members in catalog.items() if cat != category for task in members]
    return Split(name, f"holdout:{category}", train, list(catalog[category])).validate(catalog)
